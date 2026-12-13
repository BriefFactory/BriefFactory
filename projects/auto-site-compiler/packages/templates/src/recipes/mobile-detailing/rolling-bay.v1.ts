import {
  chooseMediaAsset,
  defineRecipe,
  mediaManifestFromBundle,
  requireClaimKeys,
} from "@awb/schemas";

export const mobileDetailingRollingBayV1 = defineRecipe({
  id: "mobile-detailing.rolling-bay.v1",
  vertical: "mobile-detailing",
  mode: "eligibility_only",
  eligibility(bundle) {
    const required = requireClaimKeys(bundle.claims, ["business_name", "category_label", "service_area", "cta_call"]);
    const hero = chooseMediaAsset(mediaManifestFromBundle(bundle), {
      role: "hero_bleed",
      minWidth: 1800,
      minQuality: 78,
      minimumCropScore: 0.7,
    });
    const reasons = [
      ...(!required.ok ? required.missing.map((key) => `Missing verified claim: ${key}`) : []),
      ...(!hero ? ["No owner-approved 1800px hero image meets the quality and crop thresholds."] : []),
    ];
    return reasons.length
      ? { ok: false as const, reasons }
      : {
          ok: true as const,
          score: 90,
          notes: ["Evidence is eligible for future Rolling Bay art-direction review."],
        };
  },
});

