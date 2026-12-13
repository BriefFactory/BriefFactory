// Synthetic metadata only: no image file, factual verification or media permission is asserted.
const claims = ['business_name','category_label','cta_call'].map((key,index)=>({
  id:'clm_'+key,key,kind:index===2?'cta':'identity',text:'Synthetic '+key,
  sourceFactKeys:[key],sourceRecordIds:['synthetic-source'],
  verifiedAt:'2026-01-01T00:00:00Z',freshnessDate:'2026-01-01',
}));
function asset(id,role,score) { return {
  id,filePath:'/images/prospects/fictional-compiler/'+id+'.png',sourceRecordId:'synthetic-source',
  originalFactKey:'business_media',checksum:'0'.repeat(64),mimeType:'image/png',alt:'Synthetic metadata fixture',
  provenance:'operator_observed',rights:'private_review_only',intrinsic:{width:640,height:480},
  cropCandidates:[],quality:{overall:score,sharpness:score,exposure:score,subjectClarity:score,clutterRisk:0},
  allowedRoles:[role],maxDisplayWidth:640,overlayTextAllowed:false,aggressiveCropAllowed:false,
}; }
module.exports=()=>({bundleVersion:'2',leadId:'fictional-compiler',vertical:'mobile-detailing',
  renderContext:'private_review',generatedAt:'2026-01-01T00:00:00Z',claims,
  media:[asset('asset_proof','proof_contained',60),asset('asset_tile','proof_tile',90)],
});
