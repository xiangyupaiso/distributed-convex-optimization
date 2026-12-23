// 先运行 python make_tables.py，后用 Node 24 与 @oai/artifact-tool 制表。

import { FileBlob, SpreadsheetFile, Workbook } from '@oai/artifact-tool';
import assert from 'node:assert/strict';
import fs from 'node:fs/promises';
import path from 'node:path';

const base=path.resolve(process.argv[2] || import.meta.dirname), logs=path.join(base,'results');
const out=process.argv[3];
const dest=path.join(base,'3g.xlsx');
const fields=['dataset','groups','delta','p','method','rep','status','seconds','score','iteration','scenarios','lp','lp_s_rank0','pcg','mv','calls','bytes','upper','lower','pcg_s_rank0'];
const names=['性能汇总','运行末行','检查点'];
const font='Helvetica Neue', ink='#173653', pale='#D6E9F1', title='3g  用户评分占比变化下的鲁棒优化';
const rows=[], runs=new Map();
for(const file of ['main-p1.jsonl','main-p2.jsonl','main-p4.jsonl','extra.jsonl']){
 const lines=(await fs.readFile(path.join(logs,file),'utf8')).split(/\r?\n/);
 for(const [i,line] of lines.entries()){
  if(!line.trim())continue;
  const r=JSON.parse(line), key=JSON.stringify(fields.slice(0,6).map(k=>r[k]));
  assert(!runs.has(key)||runs.get(key).status==='running');
  const row={id:rows.length+1,file,line:i+1,...r};
  rows.push(row);
  runs.set(key,row);
 }
}
const finals=[...runs.values()].sort((a,b)=>a.dataset.localeCompare(b.dataset)||a.groups-b.groups||a.delta-b.delta||a.p-b.p||a.method.localeCompare(b.method)||a.rep-b.rep);
const groups=[...Map.groupBy(finals,r=>JSON.stringify(fields.slice(0,5).map(k=>r[k]))).values()];
assert(finals.every(r=>r.status!=='running'));
assert(groups.every(g=>g.length===3));
const end=rows.length+6;
const keys=[...new Set(['id',...fields,...rows.flatMap(r=>Object.keys(r))])];
const mat=rows.map(r=>keys.map(k=>r[k]==null?null:typeof r[k]==='object'?JSON.stringify(r[k]):r[k]));
const sci='0.00000E+00',sec='0.000000',num='#,##0',pct='0%',prec='0.000000000';
const formats={id:num,groups:num,delta:pct,p:num,rep:num,seconds:sec,iteration:num,scenarios:num,lp:num,pcg_s_rank0:sec,lp_s_rank0:sec,pcg:num,mv:num,calls:num,bytes:num,upper:prec,lower:prec,reg:prec,master:prec,t:prec,line:num,N:num,budget:num};
const textcols=['dataset','method','status','weight','share','loss','file','beta','mixed'];
const widths={id:62,dataset:102,groups:78,delta:78,p:60,method:116,rep:68,status:118,lp_s_rank0:132,file:174,line:67,weight:1250,share:1250,loss:1250,beta:1250};
function layout(sheet,note,labels,widths,formats,n,left,freeze=0) {
  sheet.showGridLines=false;
  sheet.getRange('A1').format.columnWidth=2;
  sheet.getRange('A6').values=[['x']];
  sheet.getRange('A6').format.font={name:font,size:10,color:'#CED7DF'};
  sheet.getRangeByIndexes(1,1,1,labels.length).format.borders={bottom:{style:'thin',color:'#A0BCCB'}};
  sheet.getRange('B2:B5').values=[[title],[sheet.name],[null],[note]];
  sheet.getRange('B2:B5').format={font:{name:font,size:10,color:ink},verticalAlignment:'center'};
  sheet.getRange('B2').format.font={name:font,size:14,bold:true,color:ink};
  sheet.getRange('B2').format.rowHeight=24;
  sheet.getRange('B3').format.font.bold=true;
  sheet.getRange('B4').format.rowHeight=5;
  sheet.getRange('B5').format.font.italic=true;
  sheet.getRange('B5').format.rowHeight=21;
  const hdr=sheet.getRangeByIndexes(5,1,1,labels.length);
  hdr.values=[labels];
  hdr.format={fill:pale,font:{name:font,size:10,bold:true,color:ink},
    horizontalAlignment:'center',verticalAlignment:'center',wrapText:true,rowHeight:31};
  const body=sheet.getRangeByIndexes(6,1,n,labels.length);
  body.format={font:{name:font,size:10,color:'#1D3349'},verticalAlignment:'center',rowHeight:17};
  for (let i=0;i<labels.length;i++) {
    const col=body.getColumn(i);
    col.format.columnWidthPx=widths[i];
    col.format.horizontalAlignment=left.includes(i)?'left':'right';
    if (formats[i]) col.setNumberFormat(formats[i]);
  }
  sheet.freezePanes.freezeRows(6);
  if (freeze) sheet.freezePanes.freezeColumns(freeze);
  return body;
}


const wb=Workbook.create({defaultFont:font});
const [sm,det,src]=names.map(n=>wb.worksheets.add(n));
const raw=layout(src,'file 和 line 对应 results 中的日志与行号。seconds、lp_s_rank0、pcg_s_rank0 和 budget 以秒为单位。',keys,keys.map(k=>widths[k]??126),keys.map(k=>textcols.includes(k)?null:formats[k]??sci),rows.length,keys.flatMap((k,i)=>textcols.includes(k)?[i]:[]),3);
raw.values=mat;
for(const k of ['id','method','status','mixed']) raw.getColumn(keys.indexOf(k)).format.horizontalAlignment='center';
for(const k of ['weight','share','loss','beta']) raw.getColumn(keys.indexOf(k)).format.wrapText=true;
raw.format.rowHeight=32;
rows.forEach((r,i)=>{ if(r.mixed) raw.getRow(i).format.rowHeight=56; });
const table=src.tables.add(src.getRangeByIndexes(5,1,rows.length+1,keys.length),true,'RobustCheckpoints');
table.style='TableStyleLight1';
table.showFilterButton=true;

const result=layout(det,'每次运行取最后一个检查点。仅在误差上界不超过 10⁻⁵ 且未超时时记录达标用时。', 
 ['数据集','组数','转移上限','进程','算法','重复序号','结束状态','用时（秒）','误差上界','外轮数','情景数','LP 次数','进程 0 的 LP\n用时（秒）','PCG 步数','稀疏乘法','归约次数','逻辑字节','目标上界','目标下界','进程 0 的 PCG\n用时（秒）','达标用时\n（秒）','末行编号','表内位置'],
 [90,60,82,63,90,78,119,113,135,72,68,77,127,88,88,88,116,133,133,134,117,89,89],
 [...fields.map(k=>textcols.includes(k)?null:formats[k]??sci),sec,num,num],finals.length,[0,4,6],6);
result.getColumn(21).values=finals.map(r=>[r.id]);
result.getColumn(22).formulas=finals.map((_,i)=>["=MATCH(W"+(i+7)+",'检查点'!$B$7:$B$"+end+",0)"]);
det.getRangeByIndexes(6,1,finals.length,21).formulas=finals.map((_,i)=>{
  const r=i+7;
  const links=[...'CDEFGHIJKLMNOPQRSTUV'].map(c=>"=INDEX('检查点'!"+c+"$7:"+c+"$"+end+",$X"+r+")");
  return [...links,'=IF(H'+r+'="solved",I'+r+',"")'];
});
const warning={fill:'#FFF0D0',font:{color:'#804400',bold:true}};
result.getColumn(6).conditionalFormats.addCustom('=H7<>"solved"',warning);
for(const k of [4,6]) result.getColumn(k).format.horizontalAlignment='center';

const summary=layout(sm,'达标用时仅统计成功运行，其余指标取所有运行末行的中位数。转移上限表示组间可重新分配的最大评分份额。',
 ['数据集','组数','转移上限','进程','算法','总次数','达标次数','达标用时\n（秒）','外轮数','误差上界','目标上界','目标下界','情景数','LP 次数','进程 0 的 LP\n用时（秒）','PCG 步数','稀疏乘法','归约次数','逻辑字节','进程 0 的 PCG\n用时（秒）'],
 [92,60,86,64,90,70,85,110,68,127,133,133,77,76,127,92,85,85,119,134],
 [null,num,pct,num,null,num,num,sec,num,sci,prec,prec,num,num,sec,num,num,num,num,sec],groups.length,[0,4],6);
let pos=7;
summary.formulas=groups.map((g,i)=>{
  const r=i+7,tail=pos+g.length-1;
  const span=c=>"'运行末行'!"+c+pos+":"+c+tail;
  const link=c=>"='运行末行'!"+c+pos;
  const formulas=[...[...'BCDEF'].map(link),'=COUNT('+span('G')+')','=COUNT('+span('V')+')',
    '=IF(H'+r+'=0,"n.a.",MEDIAN('+span('V')+'))', ...[...'KJSTLMNOPQRU'].map(c=>'=MEDIAN('+span(c)+')')];
  pos=tail+1;
  return formulas;
});
summary.getColumn(6).conditionalFormats.addCustom('=H7<G7',warning);
summary.getColumn(4).format.horizontalAlignment='center';
summary.getColumn(7).format.font.bold=true;
groups.forEach((g,i)=>{
 if(!i||fields.slice(0,4).some(k=>g[0][k]!==groups[i-1][0][k])) summary.getRow(i).format.borders={top:{style:'thin',color:'#A9C2D7'}};
});
wb.recalculate();
const xlsx=await SpreadsheetFile.exportXlsx(wb);
const tmp=path.join(base,'3g.preview.xlsx');
await xlsx.save(tmp);
const saved=await SpreadsheetFile.importXlsx(await FileBlob.load(tmp));
const check=(a,b)=>{
 if(typeof b==='number')assert(typeof a==='number'&&Math.abs(a-b)<1e-10*Math.max(1,Math.abs(b)),a+' != '+b);
 else assert.equal(a,b);
};
const [s,d,t]=names.map((n,i)=>{
 const sh=saved.worksheets.getItemAt(i);
 assert.equal(n,sh.name);
 return sh;
});
const cells=(sheet,n,m)=>sheet.getRangeByIndexes(6,1,n,m).values;
const summaryValues=cells(s,groups.length,20);
const csv=(await fs.readFile(path.join(base,'summary.csv'),'utf8')).trim().split(/\r?\n/).slice(1);
assert.equal(csv.length,groups.length);
csv.forEach((l,i)=>l.split(',').forEach((v,j)=>check(summaryValues[i][j],[0,4].includes(j)?v:(v===''?'n.a.':Number(v)))));
const details=cells(d,finals.length,23);
finals.forEach((r,i)=>fields.forEach((k,j)=>check(details[i][j],r[k])));
const savedRows=cells(t,rows.length,keys.length);
mat.forEach((row,i)=>row.forEach((value,j)=>check(savedRows[i][j]??null,value)));
for(const sheet of [s,d,t]){
  const snap=await saved.inspect({kind:'table',range:sheet.name+'!B6:L8',include:'values,formulas',tableMaxRows:3,tableMaxCols:11,maxChars:240});
  console.log(snap.ndjson);
  if(!out) continue;
  const preview=await saved.render({sheetName:sheet.name,range:'A1:P14',scale:1,format:'png'});
  await fs.writeFile(path.join(out,'3g-'+sheet.name+'.png'),new Uint8Array(await preview.arrayBuffer()));
}
const errors=await saved.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:8}});
console.log(errors.ndjson);
const sign=finals[0].status==='solved'?-1:1;
t.getRange('I'+(finals[0].id+6)).values=[[sign===1?'solved':'timeout']];
saved.recalculate();
check(s.getRange('H7').values[0][0],groups[0].filter(r=>r.status==='solved').length+sign);
await fs.rename(tmp,dest);
await fs.rm(tmp+'.inspect.ndjson',{force:true});
console.log({checkpoints:rows.length,runs:finals.length,configurations:groups.length});
