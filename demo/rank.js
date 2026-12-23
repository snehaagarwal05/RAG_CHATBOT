const ignore = new Set("the what and how can for from does where which this that hai kya ke liye mein its all you when are application compare total tell with more than there much who will have about".split(" "));
function terms(text) {
 const alias={stipend:"pay",pays:"pay",salary:"pay",compensation:"pay",stipends:"pay",deadlines:"deadline",close:"deadline",closing:"deadline",closes:"deadline",remotely:"remote",ghar:"remote",wfh:"remote",backlog:"backlogs",eligibility:"apply",languages:"language",tests:"test",last:"deadline"};
 return (text.toLowerCase().replace(/[a-z]+-\d+/g," ").match(/[a-z0-9]+/g)||[]).filter(t=>t.length>1&&!ignore.has(t)).map(t=>alias[t]||t)
}
function rank(question,selected){
 const codes=[...new Set(question.toUpperCase().match(/[A-Z]+-\d+/g)||[])];
 if(codes.some(code=>!selected.includes(code)))return [];
 const pool=pages.filter(p=>selected.includes(p.id)&&(!codes.length||codes.includes(p.id)));
 if(!pool.length)return [];
 const words=pool.map(p=>terms(p.section+" "+p.text));
 const avg=words.reduce((n,w)=>n+w.length,0)/words.length;
 const query=[...new Set(terms(question))];
 const hits=pool.map((p,i)=>{
   let score=0;
   for(const word of query){
     const tf=words[i].filter(t=>t===word).length;
     const df=words.filter(w=>w.includes(word)).length;
     score+=Math.log1p((words.length-df+.5)/(df+.5))*tf*2.5/(tf+1.5*(.25+.75*words[i].length/avg));
   }
   return {...p,score};
 }).filter(p=>p.score>0).sort((a,b)=>b.score-a.score);
 if(query.includes("pay")||codes.length>1){
   const picked=hits.filter((p,i)=>hits.findIndex(x=>x.id===p.id)===i);
   return codes.length&&picked.length!==codes.length?[]:picked
 }
 return hits.slice(0,codes.length?1:3)
}
function totals(hits,q){
 if(!terms(q).includes("pay")||hits.length<2)return "";
 const results=[];
 const total=/total|entire|overall/i.test(q);
 for(const p of hits){
  const m=p.text.match(/INR ([0-9,]+) per month for (\w+) months/);
  if(!m)return "";
  const months=Number(m[2])||["zero","one","two","three","four","five","six"].indexOf(m[2]);
  if(months<1)return "";
  results.push([p.id,Number(m[1].replaceAll(",",""))*(total?months:1)])
 }
 results.sort((a,b)=>b[1]-a[1]); const money=n=>"₹"+n.toLocaleString("en-IN");
 return (total?"Total":"Monthly")+" pay · "+results.map(([k,v])=>k+" "+money(v)).join(" · ")+". "+results[0][0]+" leads by "+money(results[0][1]-results[1][1])+" over "+results[1][0]+"."
}
