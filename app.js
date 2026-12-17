const $=s=>document.querySelector(s);
const aciData=[{n:'Australia',mean:446.2509,sd:34.5753,color:'#27988c'},{n:'Indonesia',mean:436.4582,sd:43.2733,color:'#e37e64'},{n:'Philippines',mean:446.4098,sd:73.6278,color:'#c69c3d'}];
(function(){let host=$('#aciPlot'),lo=350,hi=540;host.innerHTML=aciData.map(d=>{let left=(d.mean-d.sd-lo)/(hi-lo)*100,width=2*d.sd/(hi-lo)*100,pos=(d.mean-lo)/(hi-lo)*100;return '<div class="aciRow"><span>'+d.n+'</span><div class="aciScale"><i class="aciRange" style="left:'+left+'%;width:'+width+'%;background:'+d.color+'"></i><i class="aciMark" style="left:calc('+pos+'% - 6px);background:'+d.color+'"></i></div><b>'+d.mean.toFixed(1)+'</b></div>'}).join('')+'<div class="axisNote"><span>350</span><span>540 ACI</span></div>'})();
const details={window:['30-second listening window','Each long recording is divided into the same half-minute sample for the cross-region ACI analysis. A shared window makes recordings easier to compare.','Why it matters · The analysis excluded 22 recordings shorter than 30 seconds.','The SurfPerch embedding workflow instead uses 5-second clips at 32 kHz.','wave'],rate:['16 kHz analysis sample rate','The ACI workflow resamples audio to 16,000 samples per second. A shared rate makes the same frequency range comparable.','Why it matters · Source recordings included both 16 kHz and 48 kHz audio.','The separate SurfPerch workflow resamples to 32 kHz.','rate'],aci:['Acoustic Complexity Index','ACI summarizes how much sound energy changes from one short frame to the next across frequency bands.','Why it matters · It gives a compact way to compare soundscape texture.','Higher ACI does not automatically mean more species, biodiversity, or a healthier reef.','change'],centroid:['Spectral centroid','The centroid is the balance point of sound energy across frequencies. Higher values often sound brighter; lower values can sound deeper.','Why it matters · It shows whether energy leans toward lower or higher frequencies.','It is affected by animals, waves, boats, and recorder response. It cannot identify a sound on its own.','centroid'],entropy:['Spectral entropy','Entropy describes whether sound energy is spread across many frequencies or concentrated in a narrower range.','Why it matters · It helps describe how tonal or noise-like a soundscape appears.','High or low entropy is not inherently good or bad; context matters.','entropy'],bands:['Frequency band energy','The spectrum can be summarized in broad low, middle, and high ranges. The analysis also inspected candidate 1–2 kHz and 2–8 kHz bands.','Why it matters · Broad bands can reveal which parts of the soundscape shift.','The candidate bands were exploratory, not validated labels for species or reef health.','bands'],rms:['RMS amplitude','RMS summarizes the average signal level over a clip, similar to how strong the recorded sound is overall.','Why it matters · It helps describe recording level and flag unusually quiet or loud clips.','Distance, hydrophone gain, and recorder setup affect amplitude. Compare known setups.','rms']};
function bars(kind){if(kind==='bands')return '<i style="--h:27%"></i><i style="--h:58%"></i><i style="--h:88%"></i>';let n=kind==='rate'?22:kind==='entropy'?34:kind==='change'?28:kind==='centroid'?27:kind==='rms'?24:30;let s='';for(let i=0;i<n;i++){let h=kind==='entropy'?22+Math.abs(Math.sin(i*2.15))*58:kind==='change'?18+Math.abs(Math.sin(i*.74)*Math.sin(i*.13))*67:kind==='centroid'?19+Math.abs(Math.sin(i*.31+.5))*50:kind==='rms'?31+Math.abs(Math.sin(i*.47))*36:kind==='rate'?25+(i%4===0?35:0):22+Math.abs(Math.sin(i*.8))*58;s+='<i style="--h:'+h+'%"></i>'}return s}
function setParam(key){let d=details[key];$('#paramTitle').textContent=d[0];$('#paramDescription').textContent=d[1];$('#paramWhy').textContent=d[2];$('#paramCaveat').textContent=d[3];$('#paramGraphic').className='miniGraphic'+(d[4]==='bands'?' bands':'');$('#paramGraphic').innerHTML=bars(d[4]);document.querySelectorAll('.paramBtn').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.param===key)))}
document.querySelectorAll('.paramBtn').forEach(b=>b.addEventListener('click',()=>setParam(b.dataset.param)));setParam('window');
const input=$('#audioFile'),drop=$('#dropZone'),status=$('#uploadStatus'),player=$('#audioPlayer');let objectUrl=null;
function setStatus(s,error){status.textContent=s;status.classList.toggle('error',!!error)}
function fft(re,im){let n=re.length,j=0;for(let i=1;i<n;i++){let bit=n>>1;for(;j&bit;bit>>=1)j^=bit;j^=bit;if(i<j){let t=re[i];re[i]=re[j];re[j]=t;t=im[i];im[i]=im[j];im[j]=t}}for(let len=2;len<=n;len<<=1){let a=-2*Math.PI/len,wr0=Math.cos(a),wi0=Math.sin(a);for(let i=0;i<n;i+=len){let wr=1,wi=0;for(let k=0;k<len/2;k++){let u=i+k,v=u+len/2,tr=wr*re[v]-wi*im[v],ti=wr*im[v]+wi*re[v];re[v]=re[u]-tr;im[v]=im[u]-ti;re[u]+=tr;im[u]+=ti;let q=wr*wr0-wi*wi0;wi=wr*wi0+wi*wr0;wr=q}}}}
function waveform(canvas,samples){let c=canvas.getContext('2d'),w=canvas.width=canvas.clientWidth*2,h=176;c.fillStyle='#f6faf8';c.fillRect(0,0,w,h);c.strokeStyle='#dce9e4';c.beginPath();c.moveTo(0,h/2);c.lineTo(w,h/2);c.stroke();c.strokeStyle='#198b7e';c.lineWidth=1.5;c.beginPath();let step=Math.max(1,Math.floor(samples.length/w));for(let x=0;x<w;x++){let a=x*step,b=Math.min(samples.length,a+step),mn=1,mx=-1;for(let i=a;i<b;i++){if(samples[i]<mn)mn=samples[i];if(samples[i]>mx)mx=samples[i]}c.moveTo(x,(1+mn)*h/2);c.lineTo(x,(1+mx)*h/2)}c.stroke()}
function spectrum(canvas,power){let c=canvas.getContext('2d'),w=canvas.width=canvas.clientWidth*2,h=204;c.fillStyle='#f6faf8';c.fillRect(0,0,w,h);let max=Math.max.apply(null,power)||1;c.strokeStyle='#218e82';c.lineWidth=2;c.beginPath();for(let i=0;i<power.length;i++){let x=i/(power.length-1)*w,y=h-20-Math.sqrt(power[i]/max)*(h-48);if(i===0)c.moveTo(x,y);else c.lineTo(x,y)}c.stroke();c.fillStyle='#718b8c';c.font='17px system-ui';[[0,'0 Hz'],[.125,'1 kHz'],[.25,'2 kHz'],[.5,'4 kHz'],[1,'8 kHz']].forEach(p=>c.fillText(p[1],p[0]*w,h-2))}
function durationText(v){let m=Math.floor(v/60),s=Math.floor(v%60);return m?m+':'+String(s).padStart(2,'0'):s+' sec'}
async function requestModels(file){let panel=document.getElementById('predictionResult');panel.innerHTML='<p class="modelWait">Running Logistic Regression and Random Forest…</p>';try{let fd=new FormData();fd.append('audio',file);let response=await fetch('/predict',{method:'POST',body:fd});let data=await response.json();if(!response.ok)throw new Error(data.error||'Model prediction failed.');populateFeatureInputs(data.features);renderPrediction(data,'#predictionResult')}catch(e){panel.innerHTML='<p class="modelWait error">Model service unavailable: '+e.message+'. The prediction service is not running. Start run_site.bat and open http://127.0.0.1:8000.</p>'}}
async function analyze(file){if(!file)return;if(file.size>100*1024*1024){setStatus('That file is over 100 MB. Choose a shorter recording.',true);return}if(!/\.wav$/i.test(file.name)){setStatus('The model service currently accepts WAV files only.',true);return}setStatus('Reading audio in this browser…');$('#signalChip').textContent='ANALYZING';try{if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=URL.createObjectURL(file);player.src=objectUrl;player.hidden=false;let AC=window.AudioContext||window.webkitAudioContext;if(!AC)throw Error('This browser does not support local audio analysis.');let ac=new AC(),buf=await ac.decodeAudioData(await file.arrayBuffer());await ac.close();window.lastAudioName=file.name;let clippingFraction=0;for(let c=0;c<buf.numberOfChannels;c++){let ch=buf.getChannelData(c);for(let i=0;i<ch.length;i++)if(Math.abs(ch[i])>=.999)clippingFraction++}clippingFraction/=buf.length*buf.numberOfChannels;setQuality(buf,file,clippingFraction);let dur=buf.duration;if(dur<30)throw Error('Please choose a WAV recording at least 30 seconds long.');let limit=30,chCount=buf.numberOfChannels,srcLen=buf.length,mono=new Float32Array(srcLen);for(let c=0;c<chCount;c++){let ch=buf.getChannelData(c);for(let i=0;i<srcLen;i++)mono[i]+=ch[i]/chCount}let dcMean=0;for(let i=0;i<srcLen;i++)dcMean+=mono[i];dcMean/=Math.max(1,srcLen);for(let i=0;i<srcLen;i++)mono[i]-=dcMean;let samples=new Float32Array(Math.floor(limit*16000)),ratio=buf.sampleRate/16000;for(let i=0;i<samples.length;i++){let p=i*ratio,j=Math.floor(p),f=p-j;samples[i]=mono[j]*(1-f)+(mono[Math.min(j+1,mono.length-1)]||0)*f}window.lastAnalysisSamples=samples;let rms=0;for(let v of samples)rms+=v*v;rms=Math.sqrt(rms/Math.max(1,samples.length));let N=2048,hop=1024,bins=N/2+1,win=new Float64Array(N);for(let i=0;i<N;i++)win[i]=.5-.5*Math.cos(2*Math.PI*i/(N-1));let acc=new Float64Array(bins),prev=null,diff=0,magSum=0,centroid=0,entropy=0,count=0;for(let start=0;start+N<=samples.length;start+=hop){let re=new Float64Array(N),im=new Float64Array(N);for(let i=0;i<N;i++)re[i]=samples[start+i]*win[i];fft(re,im);let mag=new Float64Array(bins),sum=0,weighted=0;for(let b=0;b<bins;b++){mag[b]=Math.hypot(re[b],im[b]);sum+=mag[b];weighted+=mag[b]*b*16000/N;acc[b]+=mag[b]*mag[b]}if(prev){for(let b=0;b<bins;b++)diff+=Math.abs(mag[b]-prev[b]);magSum+=sum}prev=mag;centroid+=sum?weighted/sum:0;let e=0;if(sum)for(let b=0;b<bins;b++){let q=mag[b]/sum;if(q>0)e-=q*Math.log(q)}entropy+=e/Math.log(bins);count++}let pow=Array.from(acc,x=>x/Math.max(1,count)),bands=[0,0,0],total=0;for(let b=0;b<bins;b++){let f=b*16000/N,p=pow[b];total+=p;if(f<1000)bands[0]+=p;else if(f<2000)bands[1]+=p;else if(f<=8000)bands[2]+=p}let bandSum=bands.reduce((a,b)=>a+b,0)||1;bands=bands.map(x=>100*x/bandSum);let cent=count?centroid/count:0,ent=count?entropy/count:0,change=magSum?diff/magSum:0;$('#signalTitle').textContent=file.name;$('#signalSubtitle').textContent=durationText(dur)+' original · '+buf.sampleRate.toLocaleString()+' Hz browser decode · '+durationText(limit)+' shown at 16 kHz';$('#signalChip').textContent='SIGNAL PROFILE';$('#signalContent').innerHTML='<div class="canvasWrap"><div class="canvasLabel"><span>Waveform (DC removed)</span><span>First '+durationText(limit)+'</span></div><canvas class="signalCanvas" id="waveCanvas" aria-label="Audio waveform"></canvas></div><div class="canvasWrap"><div class="canvasLabel"><span>Frequency profile · relative energy</span><span>Up to 8 kHz</span></div><canvas class="specCanvas" id="specCanvas" aria-label="Audio frequency profile"></canvas></div><div class="outputs"><div class="output"><span>Spectral centroid</span><b>'+Math.round(cent).toLocaleString()+' Hz</b><em>average center frequency</em></div><div class="output"><span>Spectral entropy</span><b>'+ent.toFixed(2)+'</b><em>spread across frequencies</em></div><div class="output"><span>AC RMS level</span><b>'+rms.toFixed(4)+'</b><em>after DC removal</em></div></div><div class="outputs"><div class="output"><span>Low · below 1 kHz</span><b>'+bands[0].toFixed(1)+'%</b><em>share of band energy</em></div><div class="output"><span>Mid · 1–2 kHz</span><b>'+bands[1].toFixed(1)+'%</b><em>share of band energy</em></div><div class="output"><span>High · 2–8 kHz</span><b>'+bands[2].toFixed(1)+'%</b><em>share of band energy</em></div></div><p class="explain">Frame-to-frame spectral change: '+change.toFixed(3)+' (browser estimate). The model server runs DC removal, 16 kHz resampling, 20 Hz high-pass filtering, and ACI calculation separately.</p>';waveform($('#waveCanvas'),samples);spectrum($('#specCanvas'),pow);await requestModels(file);setStatus('Analysis complete · '+file.name+'. Listen with the player above.')}catch(e){$('#signalChip').textContent='COULD NOT READ FILE';setStatus(e.message||'Could not decode this audio file. Try a standard WAV.',true);$('#signalSubtitle').textContent='Try a WAV recording at 16 or 48 kHz.'}}
input.addEventListener('change',e=>{const file=e.target.files[0];if(file){$('#fileActions').hidden=false;$('#selectedFileName').textContent=file.name;}analyze(file)});['dragenter','dragover'].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.add('drag')}));['dragleave','drop'].forEach(ev=>drop.addEventListener(ev,e=>{e.preventDefault();drop.classList.remove('drag')}));drop.addEventListener('drop',e=>{const file=e.dataTransfer.files[0];if(file){input.files=e.dataTransfer.files;$('#fileActions').hidden=false;$('#selectedFileName').textContent=file.name;}analyze(file)});


async function loadModelInfo(){let host=$('#featureWeights');try{let r=await fetch('/model-info');if(!r.ok)throw Error('Model information unavailable');let info=await r.json();let labels={spectral_centroid_hz:'Spectral centroid',high_band_energy:'High-band energy',spectral_entropy:'Spectral entropy',rms_amplitude:'RMS amplitude',low_band_energy:'Low-band energy',mid_band_energy:'Mid-band energy',temporal_entropy:'Temporal entropy',spectral_complexity_proxy_per_second:'Spectral change proxy',aci:'ACI',duration_seconds:'Duration'};host.innerHTML=info.feature_importance.slice().sort((a,b)=>b.importance-a.importance).map(x=>'<div class="weightRow"><span>'+(labels[x.name]||x.name)+'</span><div class="weightTrack"><i style="width:'+(x.importance*100)+'%"></i></div><b>'+(x.importance*100).toFixed(1)+'%</b></div>').join('')}catch(e){host.innerHTML='<div class="weightLoading">Start the local model service to load weights.</div>'}}loadModelInfo();

let latestPrediction=null;
let sessionHistory=[];
function renderPrediction(data,target='#predictionResult'){let rows=Object.entries(data.models).map(([name,m])=>'<div class="modelRow"><div class="modelTop"><b>'+name+'</b><strong>'+m.label+'</strong></div><div class="classBars"><span>Degraded / Low</span><i><em style="width:'+(m.probabilities['Degraded/Low']*100)+'%"></em></i><b>'+Math.round(m.probabilities['Degraded/Low']*100)+'%</b><span>Healthy / High</span><i><em style="width:'+(m.probabilities['Healthy/High']*100)+'%"></em></i><b>'+Math.round(m.probabilities['Healthy/High']*100)+'%</b></div><div class="scoreCaption">'+(m.score_type==='tree_vote_share'?'Share of Random Forest trees voting for each class.':'Logistic Regression model score for each class.')+'</div></div>').join('');let winner=data.models['Random Forest'];let interpretation=winner.label==='Healthy/High'?'The saved Random Forest assigns more tree votes to Healthy/High for these feature values.':'The saved Random Forest assigns more tree votes to Degraded/Low for these feature values.';let labels={spectral_centroid_hz:['Spectral centroid',x=>Math.round(x).toLocaleString()+' Hz'],mid_band_energy:['Mid-band energy',x=>(x*100).toFixed(1)+'%'],rms_amplitude:['RMS amplitude',x=>x.toFixed(4)],spectral_entropy:['Spectral entropy',x=>x.toFixed(3)],high_band_energy:['High-band energy',x=>(x*100).toFixed(1)+'%'],low_band_energy:['Low-band energy',x=>(x*100).toFixed(1)+'%'],temporal_entropy:['Temporal entropy',x=>x.toFixed(3)],aci:['ACI',x=>x.toFixed(1)]};let profile=(data.feature_importance||[]).slice().sort((a,b)=>b.importance-a.importance).slice(0,4).map(f=>{let label=labels[f.name],value=data.features[f.name];return label&&Number.isFinite(value)?'<div><span>'+label[0]+'</span><b>'+label[1](value)+'</b></div>':''}).join('');let notes=[];if(data.preprocessing){let p=data.preprocessing;notes.push('Preprocessed: '+p.original_sample_rate_hz.toLocaleString()+' Hz → '+p.analyzed_sample_rate_hz.toLocaleString()+' Hz · DC removed ('+p.dc_offset_removed.toFixed(5)+') · '+p.highpass_cutoff_hz+' Hz high-pass · '+p.windows_analyzed+' × 30s window'+(p.windows_analyzed>1?'s':''));if(p.clipping_fraction>0.001)notes.push('Clipping detected on '+(p.clipping_fraction*100).toFixed(2)+'% of raw samples')}if(data.calibration){let c=data.calibration;if(c.gain_uncalibrated)notes.push('Gain-invariant calibration active: uncalibrated hydrophone RMS (z='+c.rms_z_score+') neutralized for LR and marginalized across the training RMS prior for RF');if(c.ood_features&&c.ood_features.length)notes.push('Out-of-domain features bounded (±3 SD) for linear scoring: '+c.ood_features.join(', '))}let pipelineHtml=notes.length?'<div class="pipelineNote">'+notes.map(n=>'<span>'+n+'</span>').join('')+'</div>':'';let host=$(target);if(!host)return;latestPrediction=data;host.innerHTML='<div class="predictionHead"><span>Saved model outputs</span><span>Experimental · current inputs</span></div>'+pipelineHtml+rows+'<div class="predictionMeaning"><b>What this means for these values</b><p>'+interpretation+' This shows how the saved classifier categorizes the supplied acoustic features; it is not a field observation of reef condition.</p><div class="modelFeatureProfile"><span>Highest weighted inputs · current values</span><div>'+profile+'</div></div></div><p class="modelCaveat">'+data.caveat+'</p>';updateAgreement(data);addHistory(data);}
const featureForm=$('#featureForm');let featureTimer=null;function readFeatureValues(){let values={};for(const input of featureForm.elements){if(input.name){if(input.value.trim()==='')return null;let value=Number(input.value);if(!Number.isFinite(value))return null;values[input.name]=value}}return Object.keys(values).length===10?values:null}function populateFeatureInputs(features){for(const [name,value] of Object.entries(features)){let input=featureForm.elements.namedItem(name);if(input)input.value=Number(value.toPrecision(8))}const source=$('#inputSource');if(source)source.textContent='Extracted from uploaded WAV';}async function runFeaturePrediction(){let host=$('#predictionResult'),features=readFeatureValues();if(!features){host.innerHTML='<p>Enter all ten finite numeric values to run the models.</p>';return}host.innerHTML='<p class="modelWait">Updating both saved models…</p>';try{let response=await fetch('/predict-features',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({features})});let data=await response.json();if(!response.ok)throw Error(data.error||'Prediction failed.');renderPrediction(data,'#predictionResult')}catch(e){host.textContent='Could not run the model: '+e.message}}function scheduleFeaturePrediction(){clearTimeout(featureTimer);if(!readFeatureValues()){$('#predictionResult').innerHTML='<p>Enter all ten finite numeric values to run the models.</p>';return}featureTimer=setTimeout(runFeaturePrediction,350)}featureForm.addEventListener('input',scheduleFeaturePrediction);featureForm.addEventListener('submit',e=>{e.preventDefault();clearTimeout(featureTimer);runFeaturePrediction()});

featureForm.addEventListener('input',()=>{const source=$('#inputSource');if(source)source.textContent='Manual feature entry';});
const menuToggle=$('#menuToggle'),mainNav=$('#mainNav'),siteHeader=$('#siteHeader');
if(menuToggle&&mainNav){
  menuToggle.addEventListener('click',()=>{
    const open=menuToggle.getAttribute('aria-expanded')==='true';
    menuToggle.setAttribute('aria-expanded',String(!open));
    mainNav.classList.toggle('open',!open);
  });
  mainNav.querySelectorAll('a').forEach(a=>a.addEventListener('click',()=>{
    menuToggle.setAttribute('aria-expanded','false');
    mainNav.classList.remove('open');
  }));
}

window.addEventListener('scroll',()=>{
  siteHeader.classList.toggle('scrolled',window.scrollY>80);
},{passive:true});

const navLinks=[...document.querySelectorAll('.links a')];
const observedSections=navLinks.map(link=>document.querySelector(link.getAttribute('href'))).filter(Boolean);
if('IntersectionObserver' in window){
  const sectionObserver=new IntersectionObserver(entries=>{
    const visible=entries.filter(entry=>entry.isIntersecting).sort((a,b)=>b.intersectionRatio-a.intersectionRatio)[0];
    if(!visible)return;
    navLinks.forEach(link=>link.classList.toggle('active',link.getAttribute('href')===`#${visible.target.id}`));
  },{rootMargin:'-25% 0px -65% 0px',threshold:[0,.1,.25]});
  observedSections.forEach(section=>sectionObserver.observe(section));
}

const resetFeatures=$('#resetFeatures');
if(resetFeatures){
  resetFeatures.addEventListener('click',()=>{
    clearTimeout(featureTimer);
    featureForm.reset();
    const source=$('#inputSource');if(source)source.textContent='Manual feature entry';
    $('#predictionResult').innerHTML='<p>Upload a WAV or enter all ten feature values to see one prediction here.</p>';
  });
}

const removeFile=$('#removeFile'),fileActions=$('#fileActions');
if(removeFile){
  removeFile.addEventListener('click',()=>{
    input.value='';
    if(objectUrl)URL.revokeObjectURL(objectUrl);
    objectUrl=null;
    player.pause();
    player.removeAttribute('src');
    player.load();
    player.hidden=true;
    fileActions.hidden=true;
    $('#selectedFileName').textContent='';
    $('#signalTitle').textContent='Your sound profile';
    $('#signalSubtitle').textContent='Choose a recording to view its signal.';
    $('#signalChip').textContent='WAITING FOR AUDIO';
    $('#signalContent').innerHTML='<div class="placeholder">The waveform and frequency profile will appear here.</div>';
    $('#visualiserTools').hidden=true;
    $('#inputSource').textContent='Manual feature entry';
    featureForm.reset();
    $('#predictionResult').innerHTML='<p>Upload a WAV or enter all ten feature values to see one prediction here.</p>';
    setStatus('Audio is processed by the local model service.');
  });
}

function spectrogram(canvas,samples,sampleRate){
  const c=canvas.getContext('2d'),w=canvas.width=Math.max(600,canvas.clientWidth*2),h=canvas.height=260;
  c.fillStyle='#061923';c.fillRect(0,0,w,h);
  const n=512,hop=256,cols=Math.floor((samples.length-n)/hop);
  const ramp=v=>{
    v=Math.max(0,Math.min(1,v));
    if(v<.25)return [6,25,35];if(v<.5)return [34,126,172];if(v<.75)return [34,184,168];if(v<.9)return [242,198,109];return [255,128,110];
  };
  for(let col=0;col<cols;col++){
    const re=new Float64Array(n),im=new Float64Array(n);
    for(let i=0;i<n;i++)re[i]=samples[col*hop+i]*(.5-.5*Math.cos(2*Math.PI*i/(n-1)));
    fft(re,im);
    for(let bin=0;bin<n/2;bin+=2){
      const y=h-(bin/(n/2))*h;
      let mag=Math.hypot(re[bin],im[bin]);
      let v=Math.sqrt(Math.log1p(mag*20)/Math.log1p(20*1e6));
      const rgb=ramp(v);c.fillStyle=`rgb(${rgb[0]},${rgb[1]},${rgb[2]})`;
      c.fillRect(col/cols*w,y,Math.ceil(w/cols)+1,Math.max(1,h/n*2));
    }
  }
  c.fillStyle='#DDF5EF';c.font='18px ui-monospace, monospace';
  [[0,'0 Hz'],[.25,'2 kHz'],[.5,'4 kHz'],[.75,'6 kHz'],[1,'8 kHz']].forEach(p=>c.fillText(p[1],p[0]*w,h-5));
  c.strokeStyle='#FFFFFF55';c.beginPath();c.moveTo(0,h-24);c.lineTo(w,h-24);c.stroke();
  c.fillText('0:00',5,20);c.fillText(Math.round(samples.length/sampleRate)+' sec',w-80,20);
}

function setQuality(buf,file,clippingFraction){
  const panel=$('#qualityPanel');
  if(!panel)return;
  const duration=buf.duration;
  const rmsOk=buf.length?true:true;
  const durationState=duration>=30?'pass':'review';
  panel.innerHTML=`<div class="qualityItem pass">FILE · valid WAV</div><div class="qualityItem ${durationState}">DURATION · ${duration.toFixed(1)} sec</div><div class="qualityItem pass">RATE · ${buf.sampleRate} Hz</div><div class="qualityItem pass">CHANNELS · ${buf.numberOfChannels}</div><div class="qualityItem">CLIPPING · ${(clippingFraction*100).toFixed(3)}%</div>${duration<30?'<div class="qualityItem review">MODEL · 30 sec minimum</div>':''}`;
  $('#visualiserTools').hidden=false;
}

document.querySelectorAll('.viewButton').forEach(button=>{
  button.addEventListener('click',()=>{
    document.querySelectorAll('.viewButton').forEach(b=>b.classList.remove('active'));
    button.classList.add('active');
    if(button.dataset.view==='spectrum'){
      const canvas=document.createElement('canvas');
      canvas.id='spectrogramCanvas';canvas.className='specCanvas';canvas.setAttribute('aria-label','Spectrogram view');
      $('#signalContent').appendChild(canvas);
      if(window.lastAnalysisSamples) spectrogram(canvas,window.lastAnalysisSamples,16000);
    }else{
      const canvas=$('#spectrogramCanvas');if(canvas)canvas.remove();
    }
  });
});

function updateAgreement(data){
  const panel=$('#agreementPanel');
  if(!panel||!data||!data.models)return;
  const labels=Object.values(data.models).map(m=>m.label);
  const agree=labels.every(label=>label===labels[0]);
  panel.className='agreementPanel '+(agree?'agree':'differ');
  panel.textContent=agree?'Models agree — both classifiers return '+labels[0]+'.':'Models differ — the classifiers return different classes; review both outputs and ecological context.';
  const steps=document.querySelectorAll('.guidedFlow li');
  if(steps.length)steps.forEach((step,i)=>step.classList.toggle('active',i<3));
}

function addHistory(data){
  const item={time:new Date().toLocaleString(),filename:window.lastAudioName||'Manual feature run',rf:data.models['Random Forest']?.label,lr:data.models['Logistic Regression']?.label};
  sessionHistory.unshift(item);sessionHistory=sessionHistory.slice(0,8);
  const host=$('#historyList');
  host.innerHTML=sessionHistory.map(h=>'<div class="historyItem"><b>'+h.filename+'</b><span>'+h.time+'</span><span>RF: '+h.rf+'</span><span>LR: '+h.lr+'</span></div>').join('');
}

const clearHistory=$('#clearHistory');
if(clearHistory)clearHistory.addEventListener('click',()=>{sessionHistory=[];$('#historyList').innerHTML='<p class="emptyHistory">No analyses in this session yet.</p>';});

function downloadReport(kind){
  if(!latestPrediction){alert('Run a successful prediction before exporting a report.');return;}
  const report={run_date:new Date().toISOString(),filename:window.lastAudioName||null,features:latestPrediction.features,models:latestPrediction.models,caveat:latestPrediction.caveat,model_version:latestPrediction.model_version,preprocessing:latestPrediction.preprocessing||null};
  let blob,text,name;
  if(kind==='json'){text=JSON.stringify(report,null,2);name='reefsound-prediction.json';blob=new Blob([text],{type:'application/json'});}
  else{const rows=[['run_date',report.run_date],['filename',report.filename||'Manual feature run'],...Object.entries(report.features),...Object.entries(report.models).map(([n,m])=>[n,m.label]),['caveat',report.caveat]];text=rows.map(r=>r.map(v=>'"'+String(v).replaceAll('"','""')+'"').join(',')).join('\n');name='reefsound-prediction.csv';blob=new Blob([text],{type:'text/csv'});}
  const url=URL.createObjectURL(blob),a=document.createElement('a');a.href=url;a.download=name;a.click();URL.revokeObjectURL(url);
}
$('#exportJson')?.addEventListener('click',()=>downloadReport('json'));
$('#exportCsv')?.addEventListener('click',()=>downloadReport('csv'));
$('#printReport')?.addEventListener('click',()=>window.print());







