'use strict';
(() => {
 const $ = id => document.getElementById(id);
 const D = window.EXPERIMENTS;
 if (!D) { $('scope-note').textContent='实验数据未加载，请先运行导出脚本生成 data.js。'; return; }
 const groups = {control:'对照地形',gap:'真沟壑',bar:'凸块与横槛',beam:'低梁通道',slope:'纵坡与横坡',noise:'加噪楼梯',pcd:'PCD 中线',reverse:'反向坡面',offset:'平移双凸块',lanes:'PCD 偏移路线',unknown:'缺测平地',sills:'平移横槛'};
 const stageNames={passed:'通过',mapping:'建图异常',search:'搜索拒绝',spline:'样条生成',posture:'姿态筛选',map_screen:'地图筛选',reference:'参考审计',aborted:'执行中止',tracking_rejected:'跟踪拒绝',tracking:'跟踪异常'};
 const stageColors={passed:'#bde7bd',mapping:'#aca7d0',search:'#b99bc4',spline:'#a2accd',posture:'#d9bd83',map_screen:'#d9bd83',reference:'#d89a83',aborted:'#d48383',tracking_rejected:'#83b9c5',tracking:'#83b9c5'};
 const groupOf = Object.fromEntries(Object.entries(D.groups).flatMap(([g,names])=>names.map(n=>[n,g])));
 const main=Object.keys(groups).slice(0,7), extra=['reverse','offset','lanes','unknown'];
 const scopes={main,extra,sills:['sills'],all:Object.keys(groups)};
 const index = names => Object.fromEntries(names.flatMap(k=>(D.records[k]||[]).map(r=>[r.name,{...r,run:k}])));
 const baseline=index(['base','holdout_base','sills']);
 const methods={base:baseline,improved:index(['improved','holdout_new']),combined:index(['combined']),fine:index(['fine'])};
 const source='../../'+D.source;
 $('export').href=source+'/summary.csv'; $('video').src=source+'/replay/m20.mp4';
 $('video').addEventListener('error',()=>{$('video-fallback').hidden=false});
 let scope='main', method='combined', group='', selected='bar_13', page='overview';
 const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const fmt=(v,d=0)=> typeof v==='number'&&Number.isFinite(v)?v.toFixed(d):'—';
 const passed=r=>r?.stage==='passed';
 const badge=r=>r?`<span class="badge ${passed(r)?'passed':'failed'}">${esc(stageNames[r.stage]||r.stage)}</span>`:'<span class="badge missing">未运行</span>';
 function title(n){
  const fixed={flat:'平整地面',stairs:'上楼梯',down:'下楼梯',staggered_steps:'交错台阶',ridge:'脊线'};
  if(fixed[n])return fixed[n];
  const [kind,param,tail]=n.split('_');
  if(kind==='gap')return `${param} cm 真沟壑`;
  if(kind==='missing')return `${param} cm 地面缺测`;
  if(kind==='beam')return `${param} cm 低梁净高`;
  if(kind==='pair'||kind==='bar')return `${param} cm ${kind==='pair'?'双凸块':'横槛'}${tail?' · 平移 '+tail+' cm':''}`;
  if(kind==='rise'||kind==='cross')return `${param}° ${kind==='rise'?'纵坡':'横坡'}`;
  if(kind==='noise')return `楼梯 · σ ${param} mm · 种子 ${tail}`;
  if(kind==='pcd')return `${param}${tail?' · 偏移 '+tail+' cm':' · 中线'}`;
  return n;
 }
 function reason(r){
  if(!r)return '该配置没有运行此请求，不计入通过率。';
  if(passed(r))return r.name==='cross_16'?'通过当前筛选。最大轮心误差接近门限，累计侧滑仍需改进。':'参考审计及自由基座跟踪均通过当前实验门限。';
  const s=r.error||[...(r.flags||[]),...(r.tracking?.tracking_flags||[])].join(', ');
  const dict={body_clearance:'机身净空筛选拒绝，可能存在保守误拒。',collision:r.audit?.swing_touch_samples?'摆动轮出现计划外接触，参考审计拒绝。':'参考轨迹存在穿透或非轮部位碰撞。',penetration:'执行穿透超过 5 mm，触发停止或验收拒绝。',saturation:'跟踪出现执行器饱和。',leg_reach_or_reserve:'腿长或关节余量不足。',missing_support:'未找到有效支撑面。',support_height:'轮缘支撑高度偏差超过 1 mm。','no acceptable posture':'0、2、4、6 cm 的机身候选均未满足筛选。'};
  if(dict[s])return dict[s];
  if(s.includes('no route'))return '在当前格点、连通关系与搜索预算内未找到路径。';
  if(s.includes('invalid start'))return '起点或终点没有满足当前机器人约束的支撑状态。';
  return s||'当前阶段拒绝，请查看原始报告。';
 }
 function names(){return scopes[scope].flatMap(g=>D.groups[g]);}
 function records(){return names().map(n=>methods[method][n]).filter(Boolean);}
 function render(){
  const rows=records(), ok=rows.filter(passed).length;
  const pairs=rows.map(r=>[r,baseline[r.name]]).filter(([,b])=>b);
  const old=pairs.filter(([,b])=>passed(b)).length;
  const recovered=pairs.filter(([r,b])=>passed(r)&&!passed(b)).length;
  const regress=pairs.filter(([r,b])=>!passed(r)&&passed(b)).length;
  $('scope-note').textContent=`${scope==='sills'?'用于调试的平移横槛组':scope==='extra'?'同类场景的补充请求，独立列出':scope==='all'?'主实验、补充验证及调试组合并查看':'七类固定航向主实验'} · 当前配置覆盖 ${rows.length} / ${names().length} 个请求 · 未运行项不计入分母`;
  $('kpis').innerHTML=[['当前通过率',`${fmt(rows.length?100*ok/rows.length:0,1)}<small>%</small>`,`${ok} / ${rows.length} 个请求通过`],['基线通过数',`${old}<small>/ ${pairs.length}</small>`,'仅统计与当前配置共同运行的请求'],['恢复通行',`${recovered}<small>个</small>`,'从基线失败变为当前通过'],['仍待解决',`${rows.length-ok}<small>个</small>`,`${regress} 个已通过案例发生退化`]].map(([l,n,f],i)=>`<article class="kpi"><span class="kpi-index">0${i+1}</span><div class="kpi-label">${l}</div><div class="kpi-number ${i===0||i===2?'positive':''}">${n}</div><div class="kpi-foot">${f}</div></article>`).join('');
  $('comparison').innerHTML=scopes[scope].map(g=>{
   const ns=D.groups[g].filter(n=>methods[method][n]);const cur=ns.filter(n=>passed(methods[method][n])).length;
   const bs=ns.filter(n=>baseline[n]),prev=bs.filter(n=>passed(baseline[n])).length;
   return `<button class="bar-row ${group===g?'chosen':''}" data-group="${g}" aria-label="筛选${groups[g]}"><span class="group-name">${groups[g]}</span><span class="bar-tracks"><span class="bar-track"><span class="bar-fill" style="display:block;width:${bs.length?100*prev/bs.length:0}%"></span></span><span class="bar-track"><span class="bar-fill new" style="display:block;width:${ns.length?100*cur/ns.length:0}%"></span></span></span><span class="bar-count">${cur}<span style="color:#728578"> / ${ns.length}</span><small>基线 ${prev}/${bs.length}</small></span></button>`;
  }).join('');
  const counts={};rows.filter(r=>!passed(r)).forEach(r=>counts[r.stage]=(counts[r.stage]||0)+1);
  $('failure').innerHTML=Object.entries(counts).sort((a,b)=>b[1]-a[1]).map(([s,n])=>`<div class="stage"><span class="stage-dot" style="background:${stageColors[s]||'#aaa'}"></span><div><span class="stage-name">${esc(stageNames[s]||s)}</span><div class="stage-line"><i style="width:${100*n/Math.max(1,rows.length-ok)}%;background:${stageColors[s]||'#aaa'}"></i></div></div><span class="stage-count">${n}</span></div>`).join('')||'<p class="positive">当前范围全部通过。</p>';
  renderTable();
 }
 function renderTable(){
  const q=$('search').value.trim().toLowerCase(), status=$('status').value;
  const list=names().filter(n=>!group||groupOf[n]===group).filter(n=>`${n} ${title(n)} ${reason(methods[method][n])}`.toLowerCase().includes(q)).filter(n=>status==='all'||status==='passed'&&passed(methods[method][n])||status==='failed'&&methods[method][n]&&!passed(methods[method][n])||status==='recovered'&&baseline[n]&&!passed(baseline[n])&&passed(methods[method][n]));
  if(!list.includes(selected))selected=list[0];
  $('result-count').textContent=`${group?groups[group]+' · ':''}${list.length} 条记录 · 点击行查看审计详情`;
  $('rows').innerHTML=list.map(n=>{const r=methods[method][n];return `<tr tabindex="0" data-name="${esc(n)}" class="${n===selected?'selected':''}" aria-selected="${n===selected}"><td class="case"><strong>${esc(title(n))}</strong><small>${esc(n)}</small></td><td>${badge(baseline[n])}</td><td>${badge(r)}</td><td>${fmt(r?.planning_ms)}</td><td>${fmt(r?.lifts)}</td><td>${fmt(r?.tracking?.max_wheel_error_m*1000,1)}</td></tr>`}).join('');
  $('empty').hidden=!!list.length;inspect();
 }
 function inspect(){
  const r=methods[method][selected],b=baseline[selected];
  if(!selected){$('inspector').innerHTML='<p>没有选中记录。</p>';return;}
  const metrics=[['地图面片',fmt(r?.patches)],['机身抬高',r?.selected_shift_m!=null?fmt(r.selected_shift_m*100)+' cm':'—'],['轨迹时长',fmt(r?.duration_s,1)+' s'],['参考最大穿透',fmt(r?.audit?.max_penetration_m*1000,3)+' mm'],['非轮碰撞采样',fmt(r?.audit?.unwanted_samples)],['摆动轮接触采样',fmt(r?.audit?.swing_touch_samples)],['带载侧滑最大值',r?.tracking?.lateral_travel_m?fmt(Math.max(...r.tracking.lateral_travel_m)*1000,1)+' mm':'—'],['腿力矩峰值',fmt(r?.tracking?.peak_leg_torque_nm,2)+' N·m']];
  $('inspector').innerHTML=`<div class="eyebrow">CASE INSPECTOR</div><h3>${esc(title(selected))}</h3><div class="case-code">${esc(selected)}</div><div style="margin-top:14px">${badge(r)}</div><p class="detail-reason">${esc(reason(r))}</p>${metrics.map(([k,v])=>`<div class="detail-metric"><span>${k}</span><span>${v.replace('— s','—').replace('— mm','—').replace('— N·m','—')}</span></div>`).join('')}<div class="detail-note">基线 ${esc(stageNames[b?.stage]||'未运行')} → 当前 ${esc(stageNames[r?.stage]||'未运行')}<br>规划耗时来自并行实验，不能视为单核实时性能。</div>${r?`<a href="${source}/${encodeURIComponent(r.run)}/${encodeURIComponent(r.name)}/report.json" target="_blank" rel="noopener">打开原始报告 ↗</a><details><summary>查看机身选高过程 / 审计数据</summary><pre>${esc(JSON.stringify({posture_trials:r.posture_trials,audit:r.audit,error:r.error,flags:r.flags},null,2))}</pre></details>`:''}`;
 }
 $('scope').onclick=e=>{const b=e.target.closest('[data-scope]');if(!b)return;scope=b.dataset.scope;group='';document.querySelectorAll('[data-scope]').forEach(x=>x.classList.toggle('active',x===b));render();};
 $('method').onchange=e=>{method=e.target.value;render();};
 $('comparison').onclick=e=>{const b=e.target.closest('[data-group]');if(b){group=group===b.dataset.group?'':b.dataset.group;render();}};
 $('rows').onclick=e=>{const row=e.target.closest('[data-name]');if(row){selected=row.dataset.name;renderTable();}};
 $('rows').onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();e.target.closest('[data-name]')?.click();}};
 $('search').oninput=renderTable;$('status').onchange=renderTable;
 $('clear').onclick=()=>{group='';$('search').value='';$('status').value='all';render();};
 $('show-insight').onclick=()=>{scope='main';method='combined';group='bar';selected='bar_13';$('method').value=method;$('search').value='';$('status').value='all';document.querySelectorAll('[data-scope]').forEach(x=>x.classList.toggle('active',x.dataset.scope===scope));render();$('inspector').scrollIntoView({behavior:'smooth',block:'center'});};
 document.querySelectorAll('[data-page]').forEach(b=>b.onclick=()=>{page=b.dataset.page;document.querySelectorAll('[data-page]').forEach(x=>x.classList.toggle('active',x.dataset.page===page));$('overview-page').hidden=page!=='overview';$('replay-page').hidden=page!=='replay';$('breadcrumb').textContent=page==='overview'?'实验总览':'仿真回放';$('page-title').innerHTML=page==='overview'?'从地形到可执行运动<span class="title-dot">.</span>':'观察每一次接触切换<span class="title-dot">.</span>';$('page-subtitle').textContent=page==='overview'?'把每一次通过与失败，追溯到地图、接触与机器人形态。':'实际仿真录像、五点参考路径与轮地接触力。';if(page==='replay')draw();else{$('video').pause();stop();}});
 const colors=['#bde7bd','#82c7c1','#e4b978','#ba9fd0'], labels=['左前 FL','右前 FR','左后 HL','右后 HR'];
 $('trace-legend').innerHTML=['机身',...labels].map((x,i)=>`<span><i style="background:${i===0?'#e7e9dc':colors[i-1]}"></i>${x}</span>`).join('');
 let frame=0,playing=false,previous=0;
 function replay(){return D.replay[$('replay-case').value];}
 function surface(id){const c=$(id),r=c.getBoundingClientRect(),dpr=window.devicePixelRatio||1;c.width=r.width*dpr;c.height=r.height*dpr;const ctx=c.getContext('2d');ctx.scale(dpr,dpr);return {ctx,w:r.width,h:r.height};}
 function plot(id,series,limits,axis,cursor){
  const {ctx:c,w,h}=surface(id);if(!w)return;
  const [xmin,xmax,ymin,ymax]=limits,pad={l:56,r:26,t:20,b:38};
  const x=v=>pad.l+(v-xmin)/(xmax-xmin||1)*(w-pad.l-pad.r),y=v=>h-pad.b-(v-ymin)/(ymax-ymin||1)*(h-pad.t-pad.b);
  c.font='10px system-ui';c.fillStyle='#7b9181';c.strokeStyle='#2a3530';c.lineWidth=1;
  for(let i=0;i<=4;i++){const v=ymin+(ymax-ymin)*i/4;c.beginPath();c.moveTo(pad.l,y(v));c.lineTo(w-pad.r,y(v));c.stroke();c.textAlign='right';c.fillText(v.toFixed(2),pad.l-10,y(v)+4);}
  for(let i=0;i<=5;i++){const v=xmin+(xmax-xmin)*i/5;c.textAlign='center';c.fillText(v.toFixed(1),x(v),h-18);}
  c.textAlign='left';c.fillText(axis[1],15,14);c.textAlign='right';c.fillText(axis[0],w-8,h-18);
  series.forEach(s=>{c.beginPath();c.strokeStyle=s.color;c.lineWidth=s.dashed?1:1.8;c.setLineDash(s.dashed?[5,4]:[]);s.points.forEach(([a,b],i)=>i?c.lineTo(x(a),y(b)):c.moveTo(x(a),y(b)));c.stroke();c.setLineDash([]);if(s.index!=null){const p=s.points[s.index];c.beginPath();c.fillStyle=s.color;c.arc(x(p[0]),y(p[1]),4,0,Math.PI*2);c.fill();}});
  if(cursor!=null){c.setLineDash([3,5]);c.strokeStyle='#c8d9c8';c.beginPath();c.moveTo(x(cursor),pad.t);c.lineTo(x(cursor),h-pad.b);c.stroke();c.setLineDash([]);}
 }
 function draw(){
  const z=replay();if(!z){$('time-label').textContent='记录不可用';return;}
  const i=Math.round(Number($('time').value)/100*(z.time.length-1));$('time-label').textContent=fmt(z.time[i],2)+' s';
  const pts=[{points:z.pose.map(p=>[p[0],p[2]]),color:'#e7e9dc',index:i},{points:z.actual_body.map(p=>[p[0],p[2]]),color:'#778a7b',dashed:true},...colors.map((color,k)=>({points:z.feet.map(f=>[f[k][0],f[k][2]]),color,index:i}))];
  const all=pts.flatMap(s=>s.points),xs=all.map(p=>p[0]),ys=all.map(p=>p[1]);
  plot('trajectory',pts,[Math.min(...xs)-.04,Math.max(...xs)+.04,Math.min(...ys)-.03,Math.max(...ys)+.05],['X / m','Z / m']);
  const forces=colors.map((color,k)=>({points:z.time.map((t,j)=>[t,z.normal_load[j][k]]),color,index:i}));
  const max=Math.max(100,...z.normal_load.flat())*1.08;
  plot('forces',forces,[0,z.time.at(-1),0,max],['t / s','F / N'],z.time[i]);
  $('contacts').innerHTML=labels.map((l,k)=>`<span class="${z.contact[i][k]?'':'swing'}"><i style="background:${z.contact[i][k]?colors[k]:'#d9bd83'}"></i>${l} · ${z.contact[i][k]?'计划支撑':'计划摆动'}</span>`).join('');
 }
 function stop(){playing=false;$('play').textContent='▶ 播放';}
 function animate(t){if(!playing)return;const z=replay();if(previous){frame+= (t-previous)/1000/z.time.at(-1)*100;if(frame>=100){frame=100;stop();}$('time').value=frame;draw();}previous=t;if(playing)requestAnimationFrame(animate);}
 $('play').onclick=()=>{if(playing)stop();else if(replay()){frame=Number($('time').value);if(frame>=100)frame=0;playing=true;previous=0;$('play').textContent='Ⅱ 暂停';requestAnimationFrame(animate);}};
 $('time').step='.01';$('time').oninput=()=>{frame=Number($('time').value);draw();};
 $('replay-case').onchange=()=>{stop();$('time').value=0;draw();};
 window.addEventListener('resize',()=>{if(page==='replay')draw();});
 document.addEventListener('visibilitychange',()=>{if(document.hidden)stop();});
 render();
})();
