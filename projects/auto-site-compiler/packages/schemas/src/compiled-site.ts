import { z } from "zod";
import { verifiedClaimSchema, verticalSchema } from "./evidence";
import { mediaAssetSchema, rightsAllowContext } from "./media";
import { artDirectionPlanSchema } from "./recipe";

const compiledBaseSchema = z.object({
  documentKind: z.literal("compiled_recipe_v2"),
  documentVersion: z.literal("2"),
  rendererVersion: z.literal("compiled-preview-v1"),
  leadId: z.string().min(1),
  vertical: verticalSchema,
  renderContext: z.enum(["private_review", "public_promotion"]),
  claims: z.array(verifiedClaimSchema).min(1),
  media: z.array(mediaAssetSchema),
});

export const readyCompiledPreviewDocumentSchema = compiledBaseSchema.extend({
  state: z.literal("ready"),
  recipeId: z.string().regex(/^[a-z0-9-]+\.[a-z0-9-]+\.v\d+$/),
  recipeVersion: z.number().int().positive(),
  artDirectionPlan: artDirectionPlanSchema,
  failClosedReasons: z.array(z.string()).length(0),
}).superRefine((document, context) => {
  const claimIds = new Set(document.claims.map((claim) => claim.id));
  const assetIds = new Set(document.media.map((asset) => asset.id));
  for (const [index, claimId] of document.artDirectionPlan.selectedClaims.entries()) {
    if (!claimIds.has(claimId)) {
      context.addIssue({ code: "custom", path: ["artDirectionPlan", "selectedClaims", index], message: "Selected claim is absent from the claim manifest." });
    }
  }
  for (const [index, selected] of document.artDirectionPlan.selectedAssets.entries()) {
    if (!assetIds.has(selected.assetId)) {
      context.addIssue({ code: "custom", path: ["artDirectionPlan", "selectedAssets", index], message: "Selected asset is absent from the media manifest." });
    }
    const asset = document.media.find((candidate) => candidate.id === selected.assetId);
    if (asset && !rightsAllowContext(asset.rights, document.renderContext)) {
      context.addIssue({ code: "custom", path: ["artDirectionPlan", "selectedAssets", index], message: "Selected asset rights do not allow this render context." });
    }
  }
  for (const [index, asset] of document.media.entries()) {
    if (asset.captionClaimId && !claimIds.has(asset.captionClaimId)) {
      context.addIssue({ code: "custom", path: ["media", index, "captionClaimId"], message: "Media caption claim is absent from the claim manifest." });
    }
  }
});

export const blockedCompiledPreviewDocumentSchema = compiledBaseSchema.extend({
  state: z.literal("blocked"),
  recipeId: z.string().optional(),
  recipeVersion: z.number().int().positive().optional(),
  artDirectionPlan: z.undefined().optional(),
  failClosedReasons: z.array(z.string().min(1)).min(1),
});

export const compiledPreviewDocumentSchema = z.union([
  readyCompiledPreviewDocumentSchema,
  blockedCompiledPreviewDocumentSchema,
]);
export type CompiledPreviewDocument = z.infer<typeof compiledPreviewDocumentSchema>;
export type ReadyCompiledPreviewDocument = z.infer<typeof readyCompiledPreviewDocumentSchema>;
