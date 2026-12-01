/* Import the RU v3 deck, retain its masters, theme and background artwork,
 * and author the translated native content with Artifact Tool.
 * Run from review_build/en/build.mjs (a copy of this script for module lookup).
 */
import fs from 'node:fs/promises';
import path from 'node:path';
import {pathToFileURL} from 'node:url';
import {PresentationFile,FileBlob} from '@oai/artifact-tool';
const ROOT='C:/presentation', QA=ROOT+'/review_build/en';
const SKILL='C:/Users/Admin/.codex/plugins/cache/openai-primary-runtime/presentations/26.1130.10127/skills/presentations';
const {makeSpeakerNotesParagraphs}=await import(pathToFileURL(SKILL+'/container_tools/artifact_tool_utils.mjs').href);
const p=await PresentationFile.importPptx(await FileBlob.load(ROOT+'/OSCAR_KVarN_Technical_Review_RU_3.pptx'));
const source=await p.inspect({select:'$.slides[*]',include:['id','index','elements.id','elements.kind','elements.position','elements.text']});
await fs.writeFile(QA+'/authoring-source.json',JSON.stringify(source.records,null,2));
const fontPolicy={basis:'reference',families:['Calibri'],referencePath:ROOT+'/OSCAR_KVarN_Technical_Review_RU_3.pptx'};
await fs.writeFile(QA+'/font-policy.json',JSON.stringify(fontPolicy,null,2));
const m=JSON.parse(await fs.readFile(QA+'/metrics.json','utf8'));
const C={gold:'#D4AF37',text:'#DCDCDC',muted:'#B5B2A8',teal:'#2DD4BF'};
const inch=96;
function text(s,value,x,y,w,h,size=16,color=C.text,bold=false,name='Body'){
 const sh=s.shapes.add({geometry:'textbox',name,position:{left:x*inch,top:y*inch,width:w*inch,height:h*inch},fill:'none',line:{fill:'none',width:0}});
 sh.text=value;sh.text.style={typeface:'Calibri',fontSize:`${size}pt`,color,bold,verticalAlignment:'top',alignment:'left',wrap:'square',lineSpacing:1.04};
 sh.text.insets=1.44;return sh;
}
function head(s,value,y=1.18,size=22){return text(s,value,.55,y,8.35,.55,size,C.gold,true,'Panel heading');}
function body(s,value,y,h=.65,size=16){return text(s,value,.55,y,8.0,h,size);}
function rect(s,x,y,w,h,fill,line=C.gold){return s.shapes.add({geometry:'rect',position:{left:x*inch,top:y*inch,width:w*inch,height:h*inch},fill,line:{fill:line,width:.6}});}
function table(s,rows,x,y,widths,heights,size=13){
 const t=s.tables.add({rows:rows.length,columns:rows[0].length,left:x*inch,top:y*inch,width:widths.reduce((a,b)=>a+b)*inch,height:heights.reduce((a,b)=>a+b)*inch,columnWidths:widths.map(v=>v*inch),values:rows});
 t.borders.assign({fill:'#3A3423',width:.6,style:'solid'});
 t.cells.block({row:0,column:0,rowCount:rows.length,columnCount:rows[0].length}).assign({margins:{left:10.56,right:10.56,top:3.36,bottom:3.36}});
 for(let i=0;i<rows.length;i++){
  t.rows[i].height=heights[i]*inch;
  for(let j=0;j<rows[i].length;j++){
   const c=t.getCell(i,j);c.fill=i===0?'#29271F':(i%2?'#121212':'#1A1A19');
   c.text.style={typeface:'Calibri',fontSize:`${size}pt`,color:i===0?C.gold:C.text,bold:i===0,alignment:j>0&&/^[-+≈\d]/.test(rows[i][j])?'right':'left',verticalAlignment:'middle',wrap:'square'};
  }
 }
 return t;
}
const S={O:'OSCAR, https://arxiv.org/abs/2605.17757v2',K:'KVarN, https://arxiv.org/abs/2606.03458v1',T:'TurboQuant, https://arxiv.org/abs/2504.19874v1',V3:'DeepSeek-V3, https://arxiv.org/abs/2412.19437',V4:'DeepSeek-V4, https://arxiv.org/abs/2606.19348'};
function notes(s,cues,keys,details=''){
 s.speakerNotes.text=makeSpeakerNotesParagraphs({cues,sources:[...keys.map(k=>S[k]),...(details?[details]:[])]});
}
function chrome(s,n,title,footer,titleSize=19){
 text(s,title,1.93,.27,7.05,.72,titleSize,C.gold,true,'Title');
 text(s,`${String(n).padStart(2,'0')} / 15`,9.066,.225,.62,.22,8,C.muted,false,'Slide number');
 text(s,footer,.55,5.36,8.25,.18,7.5,C.muted,false,'Source');
}
// Clear the translated content while retaining the exact supplied background.
for(const rec of source.records){
 const keep=rec.elements.find(e=>e.kind==='image'&&e.position?.left===0&&e.position?.top===0&&e.position?.width===960);
 const isStatic=[0,1,2,8,10,11,12,13].includes(rec.index);
 for(const e of rec.elements)if(!(isStatic&&keep?.id===e.id))p.delete(e.id);
}
// Duplicate the cleared original pipeline slide, preserving its layout/theme.
const inserted=p.slides.items[9].duplicate();
const slides=p.slides.items;
if(slides.length!==15)throw new Error('Expected 15 slides');
let s=slides[0];
text(s,'2-bit KV-cache compression:\nA technical review of\nOSCAR and KVarN',.90,1.48,7.2,1.72,29,C.gold,true,'Title');
text(s,'Spectral covariance and\ntemporal normalization,\nwith comparisons to TurboQuant\nand DeepSeek-V4',.92,3.28,5.15,1.23,16,C.text,false,'Subtitle');
const date=text(s,'Technical review, 1 December 2026',.93,4.83,4.2,.25,10,C.muted);date.text.style={italic:true};
text(s,'01 / 15',9.066,.225,.62,.22,8,C.muted,false,'Slide number');
notes(s,['Which changes in representation reduce attention distortion at an effective rate near 2 bits? Separate measured model evidence from synthetic demonstrations and the open V4 hypothesis.'],['O','K','T','V3','V4']);

s=slides[1];chrome(s,2,'INT2: four scalar levels and attention distortion','OSCAR, Sections 2 and 5.4. Memory example: L = 32, B = 32, T = 128K, n_KV = 8, d = 128');
head(s,'100K+ tokens, batch sizes of 32–256',1.18,24);
body(s,'Every decoding step reads KV history from HBM.\nLong context and larger batches quickly make memory the constraint.',1.88,.65,16);
table(s,[['BF16','INT2 payload','INT2 at 2.28 BPE'],['512 GiB','64 GiB','≈73 GiB']],.55,2.64,[2.35,2.35,2.55],[.36,.48],15);
head(s,'2 bits per coordinate = 2² = 4 discrete scalar indices',3.65,19);
body(s,'Indices {0, 1, 2, 3} select four reconstruction levels. A uniform grid\nignores QᵀQ: error along important directions can distort logits severely.',4.18,.57,14.5);
text(s,'‖QΔKᵀ‖²_F = tr(ΔK · QᵀQ · ΔKᵀ)',.55,4.91,8.35,.36,20,C.gold,true,'Equation');
notes(s,['The scalar index is not the reconstructed value. A block scale and offset map indices to four numeric levels. The covariance-weighted loss explains why equal Euclidean errors can have different attention costs.'],['O'],'Memory = 2LBT n_KV d b / 8 bytes. 512 GiB at BF16 and 72.96 GiB at 2.28 BPE for B=32. B=256 multiplies both by eight. The stated INT2 rate is configuration dependent.');

s=slides[2];chrome(s,3,'OSCAR: attention-aware rotation and paged INT2','OSCAR, Sections 3–4 and Table 10. Approx. 2.28 BPE for G = 128 at 128K context');
head(s,'Calibrate to attention error',1.18,22);
text(s,'Keys:       C_Q = QᵀQ / N\nValues:   C_S = VᵀSᵀSV / N',.55,1.93,5.2,.87,19);
text(s,'S = softmax(QKᵀ / √d)',.55,2.88,5.0,.30,13,C.muted);
text(s,'R = U_attn · H_Had · P_br',.55,3.32,5.5,.51,25,C.gold,true,'Equation');
text(s,'Attention eigenbasis, normalized FWHT\nand bit-reversal grouping\nImportance diagonal: max/mean = 1.00',.55,4.03,5.5,.94,16);
text(s,'Sequence length T',6.43,1.19,2.55,.3,14,C.muted,false,'Panel heading');
const regs=[{y:1.66,h:.63,fill:'#2C302B',title:'Attention sinks',desc:'Sink = 64 tokens, BF16'},
 {y:2.29,h:1.55,fill:'#29271F',title:'Quantized history',desc:'Rotated + clipped INT2\n≈2.28 BPE'},
 {y:3.84,h:1.05,fill:'#15332E',title:'SWA / Recent window',desc:'Sliding Window Attention\nRecent = 256 tokens, BF16'}];
for(const r of regs){rect(s,6.43,r.y,2.50,r.h,r.fill);text(s,r.title,6.54,r.y+.08,2.30,.3,14,C.gold,true,'Panel heading');text(s,r.desc,6.54,r.y+.38,2.29,r.h-.36,11.5);}
s.shapes.add({geometry:'downArrow',position:{left:9.12*96,top:1.69*96,width:.23*96,height:3.18*96},fill:C.muted,line:{fill:'none',width:0}});
text(s,'BF16 recent protection, with older history still accessible',6.43,5.02,3.0,.29,8.5,C.muted);
notes(s,['Read the cache from top to bottom along the sequence. The recent BF16 region is a protection policy in OSCAR. Calling it SWA does not mean that OSCAR discards attention to older quantized history.'],['O'],'C_Q=QᵀQ/N and C_S=VᵀSᵀSV/N. Equalizing the diagonal preserves eigenvalues, so this is not whitening. OSCAR p6 footnote: 2.28 BPE for G128 on Qwen3-4B/GLM-4.7; G64 on Qwen3-8B/32B yields 2.53 BPE with finer metadata. Diagram is schematic, not to scale.');

const movies={4:'quant_stage1_uniform',5:'quant_stage2_lloydmax',6:'quant_stage3_vq_packing',7:'oscar_spectral_vs_hadamard',8:'kvarn_temporal_scores',10:'pipeline_step1_2_oscar_kvarn',11:'pipeline_step3_vq_dedicated'};
const mediaNotes={
4:{keys:['T'],cue:'The shared range allocates the same four levels to each axis even though the raw cloud is highly anisotropic.',detail:`Synthetic sample, 18,000 training and 6,000 test points. Shared ±3 aggregate-standard-deviation range. Held-out MSE ${m.quant_mse[0]}. Payload excludes all scales and codebooks.`},
5:{keys:['T'],cue:'First watch the cloud rotate while the uniform grid stays fixed. Then watch the same Lloyd-Max levels and thresholds slide along both axes.',detail:`The normalized two-dimensional Hadamard plus sign flip is an orthogonal rotation. It preserves covariance eigenvalues and cannot make an anisotropic ellipse circular. Shared symmetric 1D levels on both axes: ${m.shared_lloyd_max_levels.join(', ')}. Product cells remain axis-aligned rectangles. MSE ${m.quant_mse[1]}.`},
6:{keys:['T'],cue:'Joint codewords adapt to correlations that a Cartesian product of scalar quantizers cannot exploit.',detail:`Synthetic Lloyd 2D VQ at 16 codewords. Held-out MSE ${m.quant_mse[2]}. This is not an E8 lattice implementation. High-dimensional rate-distortion and lookup costs require separate measurements.`},
7:{keys:['O'],cue:'The right panel diagonalizes the covariance before the same Hadamard path acts on both panels. Compare the final importance profiles.',detail:'Synthetic d=8 example. Final max/mean=1.72 versus 1.00. Frozen-error covariance E=diag(1,0.15,...), trace(C E)/8=0.33275 versus 0.25625. The variance is a surrogate and the final covariance may retain off-diagonal terms.'},
8:{keys:['K'],cue:'Hadamard redistributes coordinate magnitudes on both sides while preserving each token norm. The right side then rescales the coded block across both axes.',detail:`Raw, unnormalized |x| histogram. Median raw ${m.raw_abs_quartiles.raw[1]}, after FWHT ${m.raw_abs_quartiles.xh[1]}. Raw amplitudes form a mixture across burst tokens and need not become globally Gaussian or have a smaller median/IQR. Token norms remain invariant under FWHT. Eight alternating variance-normalization iterations store invertible row/column scales. Restored block-INT2 score-error variances: 51.149041632 and 3.866290327. Synthetic endpoint values, not results from an LLM benchmark.`},
10:{keys:['O','K'],cue:'The first transition equalizes spectral importance. The second removes the temporal envelope in the coded representation. These are distinct, composable roles.',detail:'To make both transitions visible, the heatmap is a separable diagnostic equal to token envelope times channel importance, not reconstructed quantization error. Spectral ratio 1.72 to 1.00, token envelope ratio 8 to 1. Fixed PowerNorm gamma0.65, range0 to13.76. The diagnostic simplifies the two effects and does not prove that the real algorithms commute or are statistically independent. Select one agreed rotation and retain inverse scales. Isotropic covariance does not follow from uniform diagonal energy.'},
11:{keys:['O','K','T'],cue:'Watch rows switch from independent scalar decisions to joint two-coordinate codewords. The dedicated color scale makes the residual change visible.',detail:`Separate synthetic unit-RMS 128x8 coded tile. Scalar 4x4 product codebook versus trained 16-codeword 2D VQ. Measured coded-domain MSE ${m.vq_coded_domain_mse[0]} to ${m.vq_coded_domain_mse[1]}. Each displayed row is an actual scalar or VQ residual. This is a separate residual experiment, not the energy diagnostic on slide10. Full attention evaluation must restore inverse scales and include metadata.`},
};
for(const [number,stem] of Object.entries(movies)){
 const n=Number(number);s=slides[n-1];s.background.fill='#0D0D0D';
 const b=await fs.readFile(ROOT+'/review_en_assets/'+stem+'_poster.png');
 s.images.add({blob:b.buffer.slice(b.byteOffset,b.byteOffset+b.byteLength),contentType:'image/png',alt:'Full-screen animation',position:{left:0,top:0,width:960,height:540},fit:'contain'});
 const nte=mediaNotes[n];notes(s,[nte.cue],nte.keys,nte.detail+' English video contains the small Huawei logo and folio. Plays once with a 2.5-second final hold.');
}

s=slides[8];chrome(s,9,'Folding rotations into weights with decoupled RoPE','OSCAR, Section 4. DeepSeek-V3, Section 2.1.1. Fusion depends on the attention path');
head(s,'Values follow a linear path to W_O',1.18,21);
body(s,'W′_V = W_V R_V          W′_O = R_Vᵀ W_O\nS · (V R_V) · R_Vᵀ W_O = S V W_O',1.84,.91,20);
body(s,'SwiGLU belongs to the separate FFN / MoE block.\nIn standard attention, weight folding avoids extra online matrix multiplications.',2.87,.65,15);
table(s,[['Decoupled RoPE in MLA','Effect on the rotation'],['Content latent c_KV','Absorb R into content projections'],['Positional subvector k_pe','Keep the RoPE path separate']],.55,3.72,[2.8,4.45],[.35,.46,.46],13);
body(s,'Fusion is exact before quantization. Check compatibility with gating and normalization separately.',5.08,.22,10.5);
notes(s,['The algebra applies to the linear value/output path. Compatible content projections permit folding without changing the separate positional path.'],['O','V3'],'Row-vector convention: W_V′=W_V R_V and W_O′=R_Vᵀ W_O. Standard attention has no SwiGLU between S V and W_O. Noncommuting gates/norms require checks. Arbitrary rotations after RoPE cannot always be absorbed into W_Q.');

s=slides[11];chrome(s,12,'How much do BF16 windows explain OSCAR’s gains?','OSCAR, Tables 2, 4, 5, 30 and 32. Results use different models and evaluation protocols');
text(s,'Windows: Qwen3-4B / Gemma-4-12B',.55,1.16,3.7,.35,14,C.gold,true,'Panel heading');
text(s,'GLM-4.7, 358B: mean over five tasks',4.34,1.16,4.3,.35,14,C.gold,true,'Panel heading');
table(s,[['Configuration','Score, %'],['Qwen mean: (0, 0)','0.00'],['Qwen mean: (64, 256)','71.86'],['Gemma AIME25: sink only','0.00'],['Gemma AIME25: recent only','38.33']],.55,1.57,[2.45,1.12],[.30,.30,.30,.30,.30],11);
table(s,[['Method','Mean, %','BPE'],['QuaRot-INT2','75.14','2.25'],['TurboQuant*','78.15','3.25'],['OSCAR','78.16','2.28']],4.34,1.57,[1.65,1.0,.8],[.30,.36,.36,.36],11);
text(s,'*Single run, no mixed precision. Different bit budgets.',4.34,3.02,4.1,.24,9.5,C.muted);
body(s,'OSCAR: +3.02 pp versus QuaRot, +0.01 pp versus TurboQuant.\nTable 4, Qwen3-8B with matched windows: Hadamard 32.82%, OSCAR 70.01%.',3.30,.54,11.5);
table(s,[['Qwen3-8B, 64K: Table 32','PPL','KL'],['BF16','8.217','0'],['V-only INT2','8.218','0.0039'],['K-only INT2','23.318','1.1371']],.55,3.80,[4.0,1.55,1.7],[.27,.28,.28,.28],11.5);
body(s,'No equivalent 32B / 358B window ablation appears here. Keys and values have different sensitivity.',5.17,.17,9.5);
notes(s,['Windows matter greatly on the small-model ablations, but these results do not isolate their contribution at 32B or 358B. The matched Qwen3-8B comparison still favors the full method.'],['O'],'Verified against PDF pages6,8,37,38. Table5 Qwen3-4B means. Table30 Gemma AIME25 single-run values. Table2 GLM-4.7 five-task means. Table32 uses a simulated 64K prefix, teacher-forced WikiText2 and512 scored tokens. Do not mix this protocol with free generation.');

s=slides[12];chrome(s,13,'Does learned compression + QAT eliminate\npreconditioning gains in DeepSeek-V4?','DeepSeek-V3, Section 2.1.1. DeepSeek-V4, Sections 2.3 and 5.2.1. OSCAR, Table 33',18);
head(s,'Test the null hypothesis: zero incremental accuracy gain',1.32,19);
body(s,'Learned compression and native CSA/HCA temporal selection may reduce\nthe remaining benefit of OSCAR, KVarN or TurboQuant rotations.',1.94,.64,15.5);
table(s,[['Established architecture / training','Open empirical question'],['MLA: learned W_DKV and c_KV','Does latent geometry already suit INT2?'],['V4: CSA/HCA and FP4 QAT indexer / MoE','Can post-hoc transforms still help?']],.55,2.83,[3.55,3.70],[.38,.54,.54],12.5);
body(s,'Published V4 QAT covers MoE weights and the CSA QK indexer.\nIt does not establish 2-bit QAT of every KV coordinate.',4.42,.51,12.5);
text(s,'Related caution: GLM-5.2 GPQA 81.3% to 68.7%, with truncation 14% to 28%.',.55,5.05,8.5,.23,11,C.muted);
notes(s,['A learned projector could smooth outliers and organize latent variance during training. Treat near-optimal use of space and time, and zero benefit from post-hoc transforms, as hypotheses to test. Compare each transform with the native V4 baseline at matched effective BPE and generation limits.'],['V3','V4','O'],'DeepSeek-V4 Section5.2.1 explicitly applies MXFP4 QAT to MoE expert weights and CSA indexer QK activations. It does not claim optimal INT2 packing of every compressed KV coordinate. W_DKV is MLA notation from V3, not proof that V4 equals MLA. OSCAR Table33: GLM-5.2(753B), covariance rotation+Lloyd-Max,32K generation cap. Median reasoning trace1.69x, truncation14% to28%, jointly answered option agreement97.1%. This confounds attributing the accuracy drop to rotation alone.');

s=slides[13];chrome(s,14,'Prioritize joint codebook geometry and execution cost','Engineering thesis. These primitives optimize different objectives and have different execution costs');
head(s,'At 2 bits, geometry determines which errors remain',1.18,21);
table(s,[['Primitive','Objective'],['OSCAR: eigenbasis + FWHT','Attention importance across directions'],['KVarN: row / column scales','Coded block dynamic range'],['VQ / lattice codebook','Joint placement of reconstruction vectors']],.55,2.09,[3.0,4.25],[.40,.56,.56,.56],14);
body(s,'Measure preprocessing gains on top of V4’s native compression.\nLow rank and sparse selection alone do not prove that preprocessing is redundant.',4.46,.56,14);
body(s,'FWHT, weight folding, scale metadata and lookup have different costs on the target hardware.',5.12,.20,11);
notes(s,['Prioritize experiments by net rate-distortion and serving latency. Fixed-rate transforms can still improve attention error, while joint VQ changes the codeword geometry at a given payload.'],['O','K','T','V4'],'The claim that all spectral and temporal methods have exhausted their value remains unproven. Do not duplicate Hadamard blindly when composing methods. Hardware-aware kernels and complete effective BPE determine practical value.');

s=slides[14];chrome(s,15,'Conclusion: focus engineering effort on\noptimal vector quantization','Research priority. Verify diminishing returns through paired ablations at matched effective bit rates');
head(s,'Develop vector quantization that is efficient to execute',1.18,21);
body(s,'Joint codebooks and lattices exploit geometry across coordinates.\nAim for lower distortion at 2 bits with affordable decoding.',2.03,.76,17);
text(s,'Design the codebook and the kernel together',.55,3.12,8.0,.40,20,C.teal,true,'Panel heading');
body(s,'Fast lookup and unpacking should fit the attention pipeline and page layout.\nMeasure generation quality, complete BPE and latency on the target device.',3.66,.70,15);
text(s,'Thank you for your attention!',.55,4.62,8.0,.46,28,C.gold,true,'Panel heading');
text(s,'Questions & discussion',.55,5.13,7.2,.23,14);
notes(s,['The proposed priority is hardware-efficient joint quantization. Keep preprocessing when a controlled experiment shows that its additional quality justifies its runtime and metadata costs.'],['O','K','T','V4'],'This is an engineering recommendation, not a proof of globally optimal VQ or universally redundant preconditioning. V4 compressed entries, recent/SWA state, uncompressed tails and index cache require separate treatment.');

await fs.mkdir(QA+'/draft-slides',{recursive:true});
for(let i=0;i<slides.length;i++){
 const png=await p.export({slide:slides[i],format:'png',scale:1.5});
 await fs.writeFile(`${QA}/draft-slides/slide-${String(i+1).padStart(2,'0')}.png`,new Uint8Array(await png.arrayBuffer()));
}
await (await PresentationFile.exportPptx(p)).save(QA+'/english-native-draft.pptx');
await fs.writeFile(QA+'/media-slides.json',JSON.stringify(movies,null,2));
console.log('Saved 15-slide editable English draft');
