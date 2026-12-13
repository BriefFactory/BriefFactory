import { z } from "zod";
import { renderContextSchema, type RenderContext } from "./evidence";

export const mediaRightsSchema = z.enum([
  "private_review_only",
  "owner_public_approved",
  "owner_public_denied",
  "blocked",
]);
export type MediaRights = z.infer<typeof mediaRightsSchema>;

export const mediaProvenanceSchema = z.enum(["owner_upload", "public_profile", "operator_observed"]);
export type MediaProvenance = z.infer<typeof mediaProvenanceSchema>;

export const visualRoleSchema = z.enum([
  "logo",
  "hero_bleed",
  "hero_contained",
  "proof_contained",
  "proof_tile",
  "proof_pair",
  "service_spotlight",
  "contact_context",
  "texture",
]);
export type VisualRole = z.infer<typeof visualRoleSchema>;

export const cropCandidateSchema = z.object({
  id: z.string().regex(/^crop_[a-z0-9][a-z0-9_-]*$/),
  aspect: z.enum(["16:9", "4:5", "1:1", "3:4"]),
  x: z.number().min(0),
  y: z.number().min(0),
  width: z.number().positive(),
  height: z.number().positive(),
  score: z.number().min(0).max(1),
});

export const mediaQualitySchema = z.object({
  overall: z.number().min(0).max(100),
  sharpness: z.number().min(0).max(100),
  exposure: z.number().min(0).max(100),
  subjectClarity: z.number().min(0).max(100),
  clutterRisk: z.number().min(0).max(100),
});

export const mediaAssetSchema = z.object({
  id: z.string().regex(/^asset_[a-z0-9][a-z0-9_-]*$/),
  filePath: z.string().regex(/^\/images\/prospects\/[a-z0-9-]+\/[a-z0-9._-]+$/),
  sourceRecordId: z.string().min(1),
  originalFactKey: z.string().min(1),
  checksum: z.string().min(8),
  mimeType: z.enum(["image/jpeg", "image/png", "image/webp"]),
  alt: z.string().trim().min(1).max(240),
  captionClaimId: z.string().regex(/^clm_[a-z0-9][a-z0-9_-]*$/).optional(),
  provenance: mediaProvenanceSchema,
  rights: mediaRightsSchema,
  intrinsic: z.object({ width: z.number().int().positive(), height: z.number().int().positive() }),
  cropCandidates: z.array(cropCandidateSchema),
  quality: mediaQualitySchema,
  allowedRoles: z.array(visualRoleSchema).min(1),
  serviceAffinity: z.array(z.string().min(1)).optional(),
  maxDisplayWidth: z.number().int().positive(),
  overlayTextAllowed: z.boolean().default(false),
  aggressiveCropAllowed: z.boolean().default(false),
});
export type MediaAsset = z.infer<typeof mediaAssetSchema>;

export const mediaManifestSchema = z.object({
  manifestVersion: z.literal("2"),
  leadId: z.string().min(1),
  renderContext: renderContextSchema,
  assets: z.array(mediaAssetSchema),
}).superRefine((manifest, context) => {
  const ids = new Set<string>();
  for (const [index, asset] of manifest.assets.entries()) {
    if (ids.has(asset.id)) {
      context.addIssue({ code: "custom", path: ["assets", index, "id"], message: "Media asset IDs must be unique." });
    }
    if (asset.maxDisplayWidth > asset.intrinsic.width) {
      context.addIssue({ code: "custom", path: ["assets", index, "maxDisplayWidth"], message: "Media cannot be displayed wider than its intrinsic width." });
    }
    ids.add(asset.id);
  }
});
export type MediaManifest = z.infer<typeof mediaManifestSchema>;

export type MediaSelectionRequirements = {
  role: VisualRole;
  minWidth: number;
  minQuality: number;
  minimumCropScore?: number;
};

export function rightsAllowContext(rights: MediaRights, context: RenderContext) {
  if (rights === "blocked" || rights === "owner_public_denied") return false;
  if (context === "public_promotion") return rights === "owner_public_approved";
  return rights === "private_review_only" || rights === "owner_public_approved";
}

export function mediaEligibilityReasons(
  asset: MediaAsset,
  context: RenderContext,
  requirements: MediaSelectionRequirements,
) {
  const reasons: string[] = [];
  if (!rightsAllowContext(asset.rights, context)) reasons.push(`rights ${asset.rights} do not allow ${context}`);
  if (!asset.allowedRoles.includes(requirements.role)) reasons.push(`role ${requirements.role} is not allowed`);
  if (asset.intrinsic.width < requirements.minWidth) reasons.push(`width ${asset.intrinsic.width}px is below ${requirements.minWidth}px`);
  if (asset.maxDisplayWidth < requirements.minWidth) reasons.push(`maximum display width ${asset.maxDisplayWidth}px is below ${requirements.minWidth}px`);
  if (asset.quality.overall < requirements.minQuality) reasons.push(`quality ${asset.quality.overall} is below ${requirements.minQuality}`);
  if (requirements.minimumCropScore !== undefined) {
    const cropOk = asset.cropCandidates.some((crop) => crop.score >= requirements.minimumCropScore!);
    if (!cropOk) reasons.push(`no crop reaches score ${requirements.minimumCropScore}`);
  }
  if (requirements.role === "hero_bleed" && asset.rights !== "owner_public_approved") {
    reasons.push("full-bleed use requires owner public approval");
  }
  return reasons;
}

export function chooseMediaAsset(
  manifest: MediaManifest,
  requirements: MediaSelectionRequirements,
) {
  return [...manifest.assets]
    .filter((asset) => mediaEligibilityReasons(asset, manifest.renderContext, requirements).length === 0)
    .sort((a, b) => b.quality.overall - a.quality.overall || b.intrinsic.width - a.intrinsic.width)[0];
}

