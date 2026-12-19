// Run with a Node runtime containing @oai/artifact-tool.
// Usage: node export_model_inputs.mjs /absolute/path/to/data-package
import fs from 'node:fs/promises';
import path from 'node:path';
import { Workbook, SpreadsheetFile } from '@oai/artifact-tool';
const root=process.argv[2];
if(!root)throw new Error('Provide package root');
const specs=JSON.parse(await fs.readFile(path.join(root,'metadata/model_workbooks.json'),'utf8'));
await fs.mkdir(path.join(root,'model_inputs'),{recursive:true});
await fs.mkdir(path.join(root,'metadata/previews'),{recursive:true});
for(const spec of specs){
  const wb=Workbook.create();
  for(const [name,data] of Object.entries(spec.sheets)){
    const sh=wb.worksheets.add(name);sh.showGridLines=false;
    const rows=[data.columns,...data.data];
    sh.getRangeByIndexes(0,0,rows.length,data.columns.length).values=rows;
    const all=sh.getRangeByIndexes(0,0,rows.length,data.columns.length);
    all.format.font={name:'Arial',size:10};all.format.rowHeight=20;
    all.format.verticalAlignment='center';all.format.columnWidth=19;
    const head=sh.getRangeByIndexes(0,0,1,data.columns.length);
    head.format.fill='#263F56';head.format.font={name:'Arial',size:10,bold:true,color:'#FFFFFF'};
    head.format.wrapText=true;head.format.rowHeight=55;
    for(let c=0;c<data.columns.length;c++){
      const field=data.columns[c];const col=sh.getRangeByIndexes(0,c,rows.length,1);
      if(field==='M49_Country_Code')col.setNumberFormat('@');
      else if(field==='status'||field==='Land_account_definition')col.format.columnWidth=65;
      else if(field==='mean_AGB_kg_ha_weighted_by_area'){col.format.columnWidth=32;col.setNumberFormat('#,##0.00');}
      else if(field==='Region_label_new'||field==='Area')col.format.columnWidth=27;
      else if(field==='offtake_fraction')col.setNumberFormat('0%');
      else if(field.startsWith('Y')||field==='sum_area_ha'||field.includes('kg_ha'))col.setNumberFormat('#,##0.00');
    }
    sh.freezePanes.freezeRows(1);
    if(data.columns.includes('status')){
      const c=data.columns.indexOf('status');
      sh.getRangeByIndexes(1,c,rows.length-1,1).conditionalFormats.add('containsText',{text:'missing',format:{fill:'#FFF0D8',font:{color:'#9B4A00'}}});
    }
    wb.recalculate();
    const check=await wb.inspect({kind:'table',range:`'${name}'!A1:G5`,include:'values,formulas',tableMaxRows:5,tableMaxCols:7,maxChars:1400});
    await fs.writeFile(path.join(root,'metadata',spec.filename+'.check.json'),check.ndjson);
    const preview=await wb.render({sheetName:name,range:name==='FAO'?'A1:H8':'A1:G9',scale:1.5,format:'png'});
    await fs.writeFile(path.join(root,'metadata/previews',spec.filename+'.png'),new Uint8Array(await preview.arrayBuffer()));
  }
  const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!',options:{useRegex:true,maxResults:10},maxChars:1000});
  await fs.writeFile(path.join(root,'metadata',spec.filename+'.errors.json'),errors.ndjson);
  await (await SpreadsheetFile.exportXlsx(wb)).save(path.join(root,'model_inputs',spec.filename));
  console.log(spec.filename);
}
