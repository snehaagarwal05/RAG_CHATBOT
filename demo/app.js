const find=id=>document.getElementById(id);
function add(parent,tag,text="",style=""){const e=document.createElement(tag);e.textContent=text;e.className=style;parent.append(e);return e}
const input=find("q"),output=find("answer"),filters=[];
for(const page of pages.filter(p=>p.page===1).sort((a,b)=>a.id.localeCompare(b.id))){
 const label=add(find("docs"),"label","","file");
 const check=add(label,"input");check.type="checkbox";check.checked=true;check.value=page.id;filters.push(check);
 const wrap=add(label,"div");add(wrap,"strong",page.id);add(wrap,"small",page.title);
 check.onchange=update
}
function update(){output.replaceChildren();const n=filters.filter(x=>x.checked).length;find("count").textContent=n+" selected · "+n*4+" pages"}
function run(){
 update();const selected=filters.filter(x=>x.checked).map(x=>x.value);
 const hits=rank(input.value.trim(),selected);
 if(!hits.length)return add(output,"p",selected.length?"No matching evidence in the selected notices. Try another question or selection.":"Select at least one notice.");
 const summary=totals(hits,input.value);if(summary)add(output,"div",summary,"value");
 add(output,"h2","Matching passages");
 for(const p of hits){
  const article=add(output,"article","","finding");
  add(article,"strong",p.id+" · "+p.section);
  add(article,"p",p.text);
  const link=add(article,"a","Open "+p.file+" · page "+p.page);
  link.href=p.file+"#page="+p.page;link.target="_blank";link.rel="noopener";
 }
}
find("search").onsubmit=e=>{e.preventDefault();run()};
input.onkeydown=e=>{if(e.key==="Enter"&&!e.shiftKey){e.preventDefault();run()}};
document.querySelectorAll("[data-q]").forEach(btn=>btn.onclick=()=>{input.value=btn.dataset.q;run();output.scrollIntoView({block:"nearest",behavior:"smooth"})});update();
