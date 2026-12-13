require('./register.cjs');
const {compilePreviewDocument}=require('@awb/schemas');
const {compilerRecipeRegistry}=require('@awb/templates');
const fixture=require('./fixture.cjs');
const ready=compilePreviewDocument(fixture(),compilerRecipeRegistry);
const blocked=compilePreviewDocument({...fixture(),media:[]},compilerRecipeRegistry);
console.log(JSON.stringify({syntheticMetadataOnly:true,qualifiedFixture:ready.state,
  missingMedia:blocked.state,privateMediaPublicPromotion:compilePreviewDocument(
    {...fixture(),renderContext:'public_promotion'},compilerRecipeRegistry).state,
  renderedImages:0,externalActions:0},null,2));
