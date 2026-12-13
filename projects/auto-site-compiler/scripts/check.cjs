require('./register.cjs');
const assert=require('node:assert/strict');
const {safeReturnPath,createPasswordHash,verifyPassword}=require('../src/auth-core.ts');
const {resolvePreviewLifecycle,mayDecidePreview}=require('../src/preview-lifecycle.ts');
const {compilePreviewDocument,parseLeadCsv}=require('@awb/schemas');
const {compilerRecipeRegistry}=require('@awb/templates');
const fixture=require('./fixture.cjs');

for(const value of ['//outside.test','/\\outside.test','/\n/outside.test','https://outside.test'])assert.equal(safeReturnPath(value),'/');
assert.equal(safeReturnPath('/review/item?x=1#details'),'/review/item?x=1#details');
const hash=createPasswordHash('synthetic-password','fixture-salt',210000);
assert.equal(verifyPassword('synthetic-password',hash),true);
assert.equal(verifyPassword('wrong',hash),false);
const now=new Date('2026-01-01T00:00:00Z'),future=new Date('2026-01-02T00:00:00Z');
assert.equal(mayDecidePreview({status:'ready',previewExpiresAt:future},now),true);
for(const expiration of [null,now,new Date(NaN)])assert.equal(resolvePreviewLifecycle({status:'ready',previewExpiresAt:expiration},now).state,'expired');
assert.equal(resolvePreviewLifecycle({status:'ready',previewExpiresAt:future},new Date(NaN)).state,'expired');
for(const status of ['deleted','qa_failed','expired','unknown'])assert.notEqual(resolvePreviewLifecycle({status,previewExpiresAt:future},now).state,'active');
const document=compilePreviewDocument(fixture(),compilerRecipeRegistry);
assert.equal(document.state,'ready');
for(const selected of document.artDirectionPlan.selectedAssets){
  const asset=document.media.find(item=>item.id===selected.assetId);
  assert.ok(asset.allowedRoles.includes(selected.role));
}
assert.equal(document.artDirectionPlan.selectedAssets[0].assetId,'asset_proof');
for(const page of Object.values(document.artDirectionPlan.pages))for(const blocks of [page.desktop,page.mobile])for(const block of blocks){
  if(block.assetRole)for(const id of block.assetIds)assert.ok(document.media.find(asset=>asset.id===id).allowedRoles.includes(block.assetRole));
}
assert.equal(compilePreviewDocument({...fixture(),media:[]},compilerRecipeRegistry).state,'blocked');
assert.equal(compilePreviewDocument({...fixture(),renderContext:'public_promotion'},compilerRecipeRegistry).state,'blocked');
assert.equal(parseLeadCsv('business_name,category,city,state,website_status\nSynthetic,Detailing,Example,VA,none').leads.length,1);
assert.equal(parseLeadCsv('business_name,category,city,state,website_status\n"Synthetic, Inc",Detailing,Example,VA,none').leads.length,0);
assert.equal(parseLeadCsv('business_name,business_name,category,city,state,website_status').leads.length,0);
console.log('PASS actual policy, compiler role/rights, invalid-clock and unquoted CSV checks; synthetic metadata only');
