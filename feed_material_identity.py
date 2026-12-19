"""Reconcile harvest residues with the same material's source nutrition.

This adapter changes identity/quality only, never supply, demand, or feed-land
mass. An unknown harvest-residue composition stays unknown. In particular,
cassava leaves, woody harvest stems, root peel and starch pulp are not aliases.
Source tables are parsed again when the candidate is loaded; a hand-edited
nutrient CSV or a matching label alone cannot authorize a new coefficient.
"""
from html.parser import HTMLParser
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd


FIELDS = {
    'gross_energy': ('Gross energy', 'MJ/kg DM', 1.),
    'energy_digestibility': ('Energy digestibility, ruminants', '%', .01),
    'protein': ('Crude protein', '% DM', .01),
    'NDF': ('NDF', '% DM', .01),
    'fat': ('Ether extract', '% DM', .01),
    'CF': ('Crude fibre', '% DM', .01),
    'pig_ME': ('MEn growing pig', 'MJ/kg DM', 1.),
    'chicken_ME': ('AMEn broiler', 'MJ/kg DM', 1.),
}
# Exact plant forms. Green-pea aerial whole crop and mature dry-pea straw are
# deliberately absent: neither identifies the green-pea postharvest pool.
MATERIALS = {
    'oat_straw': ('residue_75', 12389, 1, 'Oat straw', 'common'),
    'rye_straw': ('residue_71', 14205, 1, 'Rye straw', 'common'),
    'green_pea_crop_byproduct_fresh': (
        'residue_417', 7047, 5, 'Pea, crop by-product, fresh',
        'fresh_harvest_byproduct_quality'),
    'green_pea_crop_byproduct_ensiled': (
        'residue_417', 7047, 6, 'Pea, crop by-product, ensiled',
        'ensiled_harvest_byproduct_quality'),
}
BRANCHES = {'straw_only', 'fresh_harvest_byproduct_quality',
            'ensiled_harvest_byproduct_quality'}
UNRESOLVED = 'cassava_harvest_residue_unspecified'


class MaterialTables(HTMLParser):
    """Read simple source HTML tables without an optional parser dependency."""
    def __init__(self):
        super().__init__()
        self.tables = []
        self.depth = 0
        self.rows = []
        self.row = []
        self.cell = None
        self.heading = ''
        self.h = None
        self.table_heading = ''

    def handle_starttag(self, tag, attrs):
        if tag in ['h1', 'h2', 'h3']:
            self.h = []
        if tag == 'table':
            self.depth += 1
            if self.depth == 1:
                self.rows = []
                self.table_heading = self.heading
        elif tag == 'tr' and self.depth == 1:
            self.row = []
        elif tag in ['td', 'th'] and self.depth == 1:
            self.cell = []

    def handle_data(self, data):
        if self.h is not None:
            self.h.append(data)
        if self.cell is not None:
            self.cell.append(data)

    def handle_endtag(self, tag):
        if tag in ['h1', 'h2', 'h3'] and self.h is not None:
            self.heading = ' '.join(''.join(self.h).split())
            self.h = None
        if tag in ['td', 'th'] and self.cell is not None:
            self.row.append(' '.join(''.join(self.cell).split()))
            self.cell = None
        if tag == 'tr' and self.depth == 1 and self.row:
            self.rows.append(self.row)
        if tag == 'table':
            if self.depth == 1:
                self.tables.append((self.table_heading, self.rows))
            self.depth -= 1


def verified_source(path, sha256):
    path = Path(str(path))
    if not re.fullmatch('[0-9a-f]{64}', str(sha256)) or not path.is_file():
        raise ValueError('Archived material source and SHA256 required')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha256:
        raise ValueError('Archived material source content changed')
    return data


def read_exact_table(path, table_index, expected_title):
    parser = MaterialTables()
    parser.feed(Path(path).read_text())
    if table_index < 0 or table_index >= len(parser.tables):
        raise ValueError('Source table index missing')
    title, raw = parser.tables[table_index]
    if title != expected_title:
        raise ValueError('Material identity changed: ' + str(title))
    return raw


def read_feedipedia_values(raw):
    result = {}
    for field, (parameter, unit, factor) in FIELDS.items():
        matches = [r for r in raw if len(r) > 2 and r[0] == parameter]
        if len(matches) > 1:
            raise ValueError('Ambiguous material parameter: ' + parameter)
        if matches and matches[0][1] != unit:
            raise ValueError('Unexpected material source unit: ' + parameter)
        result[field] = float(matches[0][2]) * factor if matches else np.nan
    return result


def read_rye_uncut_fat(path, sha256):
    """2014–2015 Turkey field-trial straw, not a national feed assay.

    JAS doi:10.2527/jas2017.1888 Table 4 uses CF for crude *fat*;
    Feedipedia uses CF for crude fibre. Resolve the footnote before parsing.
    Only uncut mature straw is used, not spring-clipped dual-purpose crops.
    """
    html = verified_source(path, sha256).decode('utf-8')
    if '10.2527/jas2017.1888' not in html:
        raise ValueError('Rye trial DOI identity missing')
    match = re.search(r'<section\b[^>]*\bid="tbl4"[^>]*>(.*?)</section>', html, re.S)
    if not match:
        raise ValueError('Rye trial Table 4 missing')
    section = match.group(1)
    text = ' '.join(re.sub('<[^>]+>', ' ', section).split())
    if ('as a percentage of DM' not in text or
            'CF = crude fat' not in text or
            'Nutritive value of wheat, triticale, and rye straws' not in text):
        raise ValueError('Rye trial material/unit/CF meaning unresolved')
    parser = MaterialTables()
    parser.feed(section)
    if len(parser.tables) != 1:
        raise ValueError('Ambiguous rye trial table')
    rows = parser.tables[0][1]
    if len(rows) < 3 or rows[0][1:4] != ['Rye', 'Triticale', 'Wheat'] or rows[1][1] != 'Uncut':
        raise ValueError('Rye uncut treatment column changed')
    fat = [r for r in rows if r[0] == 'CF']
    if len(fat) != 1 or not re.fullmatch(r'\d+(?:\.\d+)?[a-z]*', fat[0][1]):
        raise ValueError('Rye uncut crude fat value missing')
    return float(re.match(r'\d+(?:\.\d+)?', fat[0][1]).group()) / 100.


def _check_values(row, expected):
    for field, value in expected.items():
        actual = pd.to_numeric(row.get(field, np.nan), errors='coerce')
        if pd.isna(value) and pd.isna(actual):
            continue
        if not np.isfinite(actual) or not np.isfinite(value) or not np.isclose(actual, value, rtol=1e-12, atol=1e-12):
            raise ValueError('Nutrient differs from same-material source: ' + field)


def load_material_quality_overrides(nutrients_path, mappings_path, branch):
    """Return verified catalog rows and selected unique pool mappings.

    ``straw_only`` does not select a pea-processing assumption. Other branches
    select exactly one green-pea form. Cassava stays explicitly unresolved in
    every branch until composition fractions and processing are sourced.
    """
    if branch not in BRANCHES:
        raise ValueError('Explicit named residue quality branch required')
    catalog = pd.read_csv(nutrients_path)
    mapping = pd.read_csv(mappings_path)
    if 'item' not in catalog or catalog.item.isna().any() or catalog.item.duplicated().any():
        raise ValueError('Unique material catalog required')
    required = {'pool', 'nutrient_material', 'source_kind', 'branch', 'source_sha256'}
    if not required <= set(mapping):
        raise ValueError('Explicit material mapping and source proof required')
    if set(catalog.item) - (set(MATERIALS) | {UNRESOLVED}):
        raise ValueError('Unreviewed material identity')
    verified = []
    for row in catalog.to_dict('records'):
        item = row['item']
        source = verified_source(row.get('source_locator'), row.get('source_sha256'))
        if item == UNRESOLVED:
            from io import BytesIO
            rpr = pd.read_csv(BytesIO(source))
            if not {'Item Code', 'Item', 'RPR', 'Dry_matter', 'UsedRes'} <= set(rpr):
                raise ValueError('Cassava harvest-residue ratio source missing')
            cassava = rpr[pd.to_numeric(rpr['Item Code'], errors='coerce').eq(125)]
            if cassava.empty or not cassava.Item.eq('Cassava').all():
                raise ValueError('Cassava harvest-residue source identity changed')
            values = {field: np.nan for field in FIELDS}
        else:
            pool, node, index, title, _ = MATERIALS[item]
            if (row.get('source_url') != f'https://www.feedipedia.org/node/{node}' or
                    row.get('material_title') != title or row.get('source_table_index') != index):
                raise ValueError('Material identity/table metadata changed')
            values = read_feedipedia_values(read_exact_table(row['source_locator'], index, title))
            overlay = row.get('fat_overlay_source_locator')
            if pd.notna(overlay) and str(overlay).strip():
                if item != 'rye_straw' or pd.notna(values['fat']):
                    raise ValueError('Fat overlay only permitted for missing rye straw fat')
                values['fat'] = read_rye_uncut_fat(overlay, row.get('fat_overlay_source_sha256'))
        values['digestible_energy'] = values['gross_energy'] * values['energy_digestibility']
        values['protein_monogastric'] = values['protein']
        _check_values(row, values)
        row.update(values)
        row['ruminant_required_fields_complete'] = all(np.isfinite(values[k]) for k in ['gross_energy', 'digestible_energy', 'protein', 'NDF', 'fat'])
        row['poultry_required_fields_complete'] = all(np.isfinite(values[k]) for k in ['chicken_ME', 'protein_monogastric', 'CF', 'fat'])
        verified.append(row)
    verified = pd.DataFrame(verified).set_index('item', drop=False)
    selected = []
    for row in mapping.to_dict('records'):
        item = row['nutrient_material']
        if item not in verified.index:
            raise ValueError('Mapped material lacks verified nutrition source')
        expected_pool, expected_branch = ('residue_125', 'common') if item == UNRESOLVED else (MATERIALS[item][0], MATERIALS[item][4])
        if row['pool'] != expected_pool or row['source_kind'] != 'crop_residue' or row['branch'] != expected_branch:
            raise ValueError('Parent crop/material form mapping changed')
        if row['source_sha256'] != verified.loc[item, 'source_sha256']:
            raise ValueError('Pool mapping source does not match material source')
        if expected_branch in {'common', branch}:
            selected.append(row)
    selected = pd.DataFrame(selected, columns=mapping.columns)
    if selected.pool.duplicated().any():
        raise ValueError('More than one material form selected for one physical pool')
    return verified.loc[selected.nutrient_material].reset_index(drop=True), selected.reset_index(drop=True)


def apply_material_identity_overrides(source_recipe, capacities, mappings):
    """Keep every kg and capacity while replacing explicit residue identities.

    Use mappings returned by ``load_material_quality_overrides``. Return
    ``(recipe, identities, audit)``; identities override pool mixtures after
    their construction, including pools not present in the historical recipe.
    """
    if capacities.pool.isna().any() or capacities.pool.duplicated().any() or mappings.pool.duplicated().any():
        raise ValueError('Unique physical pools required')
    out = source_recipe.copy(deep=True)
    identities, audit = {}, []
    for row in mappings.to_dict('records'):
        pool, material = row['pool'], row['nutrient_material']
        expected_pool = 'residue_125' if material == UNRESOLVED else MATERIALS.get(material, (None,))[0]
        if pool != expected_pool or row['source_kind'] != 'crop_residue':
            raise ValueError('Harvest residue cannot change material category')
        mask = out.pool.eq(pool)
        if mask.any() and not out.loc[mask, 'source_kind'].eq('crop_residue').all():
            raise ValueError('Existing pool contains another physical source kind')
        cap = capacities[capacities.pool.eq(pool)]
        if cap.empty:
            if mask.any():
                raise ValueError('Mapped source recipe has no physical capacity row')
            continue
        old = sorted(set(out.loc[mask, 'nutrient_material']))
        mass = float(out.loc[mask, 'annual_dm_kg'].sum())
        out.loc[mask, 'nutrient_material'] = material
        identities[pool] = (material, 'crop_residue')
        audit.append(dict(pool=pool, previous_materials=json.dumps(old), nutrient_material=material,
                          prior_dm_kg_before=mass, prior_dm_kg_after=mass,
                          capacity_dm_kg=float(cap.capacity_dm_kg.iloc[0]),
                          capacity_changed=False, source_id=row.get('source_id'),
                          source_locator=row.get('source_locator'), source_sha256=row['source_sha256'],
                          policy='same_harvest_material_quality_only',
                          quality_unresolved=material == UNRESOLVED))
    return out, identities, pd.DataFrame(audit)
