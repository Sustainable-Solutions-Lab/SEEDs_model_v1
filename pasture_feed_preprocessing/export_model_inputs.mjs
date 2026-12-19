// Usage: node export_model_inputs.mjs /absolute/path/to/data-package
import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';

const root = process.argv[2];
if (!root) throw new Error('Provide package root');
const metadata = path.join(root, 'metadata');
const specs = JSON.parse(await fs.readFile(path.join(metadata, 'model_workbooks.json'), 'utf8'));
const output = path.join(root, 'model_inputs');
await fs.mkdir(output, {recursive: true});

for (const {filename, sheets} of specs) {
  const workbook = Workbook.create();
  for (const [name, {columns, data}] of Object.entries(sheets)) {
    const sheet = workbook.worksheets.add(name);
    const rows = [columns, ...data];
    sheet.getRangeByIndexes(0, 0, rows.length, columns.length).values = rows;
    for (const [index, field] of columns.entries()) {
      const column = sheet.getRangeByIndexes(0, index, rows.length, 1);
      if (field === 'M49_Country_Code') column.setNumberFormat('@');
      else if (field === 'offtake_fraction') column.setNumberFormat('0%');
      else if (field.startsWith('Y') || field === 'sum_area_ha' || field.includes('kg_ha')) {
        column.setNumberFormat('#,##0.00');
      }
    }
    sheet.freezePanes.freezeRows(1);
    workbook.recalculate();
    const check = await workbook.inspect({
      kind: 'table', range: `'${name}'!A1:G5`, include: 'values,formulas',
      tableMaxRows: 5, tableMaxCols: 7, maxChars: 1400
    });
    await fs.writeFile(path.join(metadata, filename + '.check.json'), check.ndjson);
  }
  const errors = await workbook.inspect({
    kind: 'match', searchTerm: '#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!',
    options: {useRegex: true, maxResults: 10}, maxChars: 1000
  });
  await fs.writeFile(path.join(metadata, filename + '.errors.json'), errors.ndjson);
  await (await SpreadsheetFile.exportXlsx(workbook)).save(path.join(output, filename));
  console.log(filename);
}
