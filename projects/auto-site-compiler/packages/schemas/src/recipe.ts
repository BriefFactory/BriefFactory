import { z } from "zod";
import { type CompilerVertical, type VerifiedClaim, verifiedClaimSchema } from "./evidence";
import { mediaAssetSchema, mediaManifestSchema, visualRoleSchema, type MediaManifest } from "./media";

export const layoutBlockSchema = z.object({
  id: z.string().regex(/^block_[a-z0-9][a-z0-9_-]*$/),
  type: z.enum([
    "containedHero",
    "identityHeader",
    "directActions",
    "serviceRows",
    "proofGallery",
    "reviewSummary",
    "reviewQuotes",
    "contactDetails",
    "disclosureLine",
  ]),
  claimIds: z.array(z.string().regex(/^clm_[a-z0-9][a-z0-9_-]*$/)),
  assetIds: z.array(z.string().regex(/^asset_[a-z0-9][a-z0-9_-]*$/)),
  assetRole: visualRoleSchema.optional(),
  maxItems: z.number().int().positive().max(12).optional(),
});
export type LayoutBlock = z.infer<typeof layoutBlockSchema>;

export const artDirectionPlanSchema = z.object({
  planVersion: z.literal("1"),
  recipeId: z.string().regex(/^[a-z0-9-]+\.[a-z0-9-]+\.v\d+$/),
  recipeVersion: z.number().int().positive(),
  rationale: z.array(z.string().min(1)).min(1),
  blockedTreatments: z.array(z.string().min(1)),
  selectedClaims: z.array(z.string().regex(/^clm_[a-z0-9][a-z0-9_-]*$/)).min(1),
  selectedAssets: z.array(z.object({
    assetId: z.string().regex(/^asset_[a-z0-9][a-z0-9_-]*$/),
    cropId: z.string().regex(/^crop_[a-z0-9][a-z0-9_-]*$/).optional(),
    role: visualRoleSchema,
  })),
  pages: z.object({
    home: z.object({
      desktop: z.array(layoutBlockSchema).min(1),
      mobile: z.array(layoutBlockSchema).min(1),
    }),
    services: z.object({
      desktop: z.array(layoutBlockSchema).min(1),
      mobile: z.array(layoutBlockSchema).min(1),
    }).optional(),
    contact: z.object({
      desktop: z.array(layoutBlockSchema).min(1),
      mobile: z.array(layoutBlockSchema).min(1),
    }).optional(),
  }),
}).superRefine((plan, context) => {
  const selectedClaims = new Set(plan.selectedClaims);
  const selectedAssets = new Set(plan.selectedAssets.map((asset) => asset.assetId));
  for (const [pageName, page] of Object.entries(plan.pages)) {
    if (!page) continue;
    for (const viewport of ["desktop", "mobile"] as const) {
      for (const [index, block] of page[viewport].entries()) {
        for (const claimId of block.claimIds) {
          if (!selectedClaims.has(claimId)) {
            context.addIssue({ code: "custom", path: ["pages", pageName, viewport, index, "claimIds"], message: `Block references unselected claim ${claimId}.` });
          }
        }
        for (const assetId of block.assetIds) {
          if (!selectedAssets.has(assetId)) {
            context.addIssue({ code: "custom", path: ["pages", pageName, viewport, index, "assetIds"], message: `Block references unselected asset ${assetId}.` });
          }
        }
      }
    }
  }
});
export type ArtDirectionPlan = z.infer<typeof artDirectionPlanSchema>;

export const prospectEvidenceBundleSchema = z.object({
  bundleVersion: z.literal("2"),
  leadId: z.string().min(1),
  vertical: z.enum(["mobile-detailing", "landscaping", "pressure-washing"]),
  renderContext: z.enum(["private_review", "public_promotion"]),
  generatedAt: z.string().datetime({ offset: true }),
  claims: z.array(verifiedClaimSchema).min(1),
  media: z.array(mediaAssetSchema),
}).superRefine((bundle, context) => {
  if (bundle.claims.length === 0) context.addIssue({ code: "custom", path: ["claims"], message: "At least one verified claim is required." });
});
export type ProspectEvidenceBundle = z.infer<typeof prospectEvidenceBundleSchema>;

export type EligibilityResult =
  | { ok: true; score: number; notes: string[] }
  | { ok: false; reasons: string[] };

export type RecipeDefinition = {
  id: `${string}.v${number}`;
  vertical: CompilerVertical;
  mode: "render_enabled" | "eligibility_only";
  eligibility(bundle: ProspectEvidenceBundle): EligibilityResult;
  compile?: (bundle: ProspectEvidenceBundle) => ArtDirectionPlan;
};

export function defineRecipe<const T extends RecipeDefinition>(recipe: T) {
  return recipe;
}

export function requireClaimKeys(claims: VerifiedClaim[], keys: string[]) {
  const present = new Set(claims.map((claim) => claim.key));
  const missing = keys.filter((key) => !present.has(key));
  return missing.length === 0 ? { ok: true as const } : { ok: false as const, missing };
}

export function mediaManifestFromBundle(bundle: ProspectEvidenceBundle): MediaManifest {
  return mediaManifestSchema.parse({
    manifestVersion: "2",
    leadId: bundle.leadId,
    renderContext: bundle.renderContext,
    assets: bundle.media,
  });
}
