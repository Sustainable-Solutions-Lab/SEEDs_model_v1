"""Explicit additions to future net-export capacity, in physical tonnes per year."""
from math import isfinite


def normalize_export_capacity_additions(rows, base_year):
    """Validate scenario input once; the model consumes the resulting typed map."""
    if rows is None:
        return {}
    if not isinstance(rows, (list, tuple)):
        raise ValueError('trade_export_capacity_additions must be a list of records')
    result: dict[tuple[str, str, int], float] = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('export capacity addition must be a record')
        group = row.get('cap_group')
        commodity = row.get('commodity')
        year = row.get('year')
        amount = row.get('additional_export_t')
        basis = row.get('basis')
        if (not isinstance(group, str) or not group.strip()
                or not isinstance(commodity, str) or not commodity.strip()
                or not isinstance(year, int) or isinstance(year, bool) or year <= base_year
                or not isinstance(amount, (int, float)) or isinstance(amount, bool)
                or not isfinite(amount) or amount < 0
                or not isinstance(basis, str) or not basis.strip()):
            raise ValueError(f'invalid future export capacity addition: {row!r}')
        key = (group.strip(), commodity.strip(), year)
        if key in result:
            raise ValueError(f'duplicate export capacity addition: {key!r}')
        result[key] = float(amount)
    return result
