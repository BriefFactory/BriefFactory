import {
  artDirectionPlanSchema,
  claimIdsForKeys,
  chooseMediaAsset,
  mediaManifestFromBundle,
  requireClaimKeys,
  type ArtDirectionPlan,
  type CompilerVertical,
  type ProspectEvidenceBundle,
  type VisualRole,
} from "@awb/schemas";

const BASE_CLAIMS = ["business_name", "category_label", "cta_call"];

export function containedProofEligibility(bundle: ProspectEvidenceBundle, vertical: CompilerVertical) {
  if (bundle.vertical !== vertical) return { ok: false as const, reasons: [`Expected ${vertical} evidence.`] };
  const required = requireClaimKeys(bundle.claims, BASE_CLAIMS);
  const proof = chooseMediaAsset(mediaManifestFromBundle(bundle), {
    role: "proof_contained",
    minWidth: 320,
    minQuality: 40,
  });
  const reasons = [
    ...(!required.ok ? required.missing.map((key) => `Missing verified claim: ${key}`) : []),
    ...(!proof ? ["No rights-eligible proof image at least 320px wide."] : []),
  ];
  return reasons.length
    ? { ok: false as const, reasons }
    : {
        ok: true as const,
        score: 65 + Math.min(bundle.media.length, 6),
        notes: ["Sparse or low-resolution media is constrained to native-size contained proof."],
      };
}

function presentKeys(bundle: ProspectEvidenceBundle, keys: string[]) {
  const available = new Set(bundle.claims.map((claim) => claim.key));
  return keys.filter((key) => available.has(key));
}

function block(
  id: string,
  type: ArtDirectionPlan["pages"]["home"]["desktop"][number]["type"],
  bundle: ProspectEvidenceBundle,
  claimKeys: string[],
  assetIds: string[] = [],
  assetRole?: VisualRole,
  maxItems?: number,
) {
  return {
    id,
    type,
    claimIds: claimIdsForKeys(bundle.claims, presentKeys(bundle, claimKeys)),
    assetIds,
    ...(assetRole ? { assetRole } : {}),
    ...(maxItems ? { maxItems } : {}),
  };
}

export function compileContainedProofPlan(
  bundle: ProspectEvidenceBundle,
  recipeId: `${string}.v${number}`,
  vertical: CompilerVertical,
): ArtDirectionPlan {
  const proof = chooseMediaAsset(mediaManifestFromBundle(bundle), {
    role: "proof_contained",
    minWidth: 320,
    minQuality: 40,
  });
  if (!proof) throw new Error(`${recipeId} cannot compile without contained proof media.`);

  const proofAssets = bundle.media
    .filter((asset) => asset.allowedRoles.includes("proof_tile"))
    .filter((asset) => asset.rights === "owner_public_approved" || (bundle.renderContext === "private_review" && asset.rights === "private_review_only"))
    .sort((a, b) => b.quality.overall - a.quality.overall)
    .slice(0, 6);
  const assetIds = proofAssets.map((asset) => asset.id);
  const selectedClaims = bundle.claims.map((claim) => claim.id);
  const version = Number(recipeId.match(/\.v(\d+)$/)?.[1] ?? 1);
  const identity = ["business_name", "category_label", "service_area"];
  const services = bundle.claims.filter((claim) => claim.kind === "service").map((claim) => claim.key);
  const actions = ["cta_call", "cta_email"];
  const reviews = bundle.claims.filter((claim) => claim.kind === "review_summary" || claim.kind === "review_quote").map((claim) => claim.key);
  const contact = ["phone", "email", "service_area"];
  const disclosures = bundle.claims.filter((claim) => claim.kind === "disclosure").map((claim) => claim.key);

  return artDirectionPlanSchema.parse({
    planVersion: "1",
    recipeId,
    recipeVersion: version,
    rationale: [
      `${vertical} evidence supports a contained proof composition.`,
      "Images remain at or below intrinsic width with no overlay copy or aggressive crops.",
      "Desktop and mobile block order is authored independently.",
    ],
    blockedTreatments: [
      "full-bleed hero",
      "image overlay copy",
      "aggressive crops",
      "before-and-after claims without chronology evidence",
      "public promotion without owner media approval",
    ],
    selectedClaims,
    selectedAssets: [
      { assetId: proof.id, role: "proof_contained" as const },
      ...proofAssets.filter((asset) => asset.id !== proof.id).map((asset) => ({
        assetId: asset.id, role: "proof_tile" as const,
      })),
    ],
    pages: {
      home: {
        desktop: [
          block("block_home_identity_desktop", "identityHeader", bundle, identity),
          block("block_home_proof_desktop", "containedHero", bundle, disclosures, [proof.id], "proof_contained", 1),
          block("block_home_actions_desktop", "directActions", bundle, actions),
          block("block_home_services_desktop", "serviceRows", bundle, services),
          block("block_home_gallery_desktop", "proofGallery", bundle, disclosures, assetIds, "proof_tile", 6),
          block("block_home_reviews_desktop", "reviewQuotes", bundle, reviews),
        ],
        mobile: [
          block("block_home_identity_mobile", "identityHeader", bundle, identity),
          block("block_home_actions_mobile", "directActions", bundle, actions),
          block("block_home_proof_mobile", "containedHero", bundle, disclosures, [proof.id], "proof_contained", 1),
          block("block_home_services_mobile", "serviceRows", bundle, services),
          block("block_home_reviews_mobile", "reviewSummary", bundle, reviews),
          block("block_home_gallery_mobile", "proofGallery", bundle, disclosures, assetIds.slice(0, 4), "proof_tile", 4),
        ],
      },
      services: {
        desktop: [
          block("block_services_identity_desktop", "identityHeader", bundle, identity),
          block("block_services_rows_desktop", "serviceRows", bundle, services),
          block("block_services_proof_desktop", "proofGallery", bundle, disclosures, assetIds, "proof_tile", 6),
          block("block_services_actions_desktop", "directActions", bundle, actions),
        ],
        mobile: [
          block("block_services_identity_mobile", "identityHeader", bundle, identity),
          block("block_services_actions_mobile", "directActions", bundle, actions),
          block("block_services_rows_mobile", "serviceRows", bundle, services),
          block("block_services_proof_mobile", "proofGallery", bundle, disclosures, assetIds.slice(0, 4), "proof_tile", 4),
        ],
      },
      contact: {
        desktop: [
          block("block_contact_identity_desktop", "identityHeader", bundle, identity),
          block("block_contact_details_desktop", "contactDetails", bundle, contact),
          block("block_contact_actions_desktop", "directActions", bundle, actions),
          block("block_contact_disclosure_desktop", "disclosureLine", bundle, disclosures),
        ],
        mobile: [
          block("block_contact_identity_mobile", "identityHeader", bundle, identity),
          block("block_contact_actions_mobile", "directActions", bundle, actions),
          block("block_contact_details_mobile", "contactDetails", bundle, contact),
          block("block_contact_disclosure_mobile", "disclosureLine", bundle, disclosures),
        ],
      },
    },
  });
}

