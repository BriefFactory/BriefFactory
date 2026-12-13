import {
  claimBundleSchema,
  compilePreviewDocument,
  mediaAssetSchema,
  prospectEvidenceBundleSchema,
  verifiedFact,
  verifiedFactValue,
  type ClaimKind,
  type CompilerVertical,
  type Lead,
  type MediaAsset,
  type RenderContext,
  type VerifiedClaim,
} from "@awb/schemas";
import { compilerRecipeRegistry } from "@awb/templates";

function verticalForLead(lead: Lead): CompilerVertical {
  const category = verifiedFactValue(lead, "category").toLowerCase();
  if (category.includes("detail")) return "mobile-detailing";
  if (category.includes("landscap") || category.includes("lawn") || category.includes("groundskeep")) return "landscaping";
  if (category.includes("pressure") || category.includes("power wash") || category.includes("soft wash")) return "pressure-washing";
  throw new Error(`No Compiler v2 vertical mapping for verified category: ${category || "missing"}`);
}

function isoVerifiedAt(value: string) {
  return value.includes("T") ? new Date(value).toISOString() : new Date(`${value}T00:00:00.000Z`).toISOString();
}

function claimId(key: string) {
  return `clm_${key.replace(/[^a-z0-9_-]+/gi, "_").toLowerCase()}`;
}

function claimFromFact(
  lead: Lead,
  key: Parameters<typeof verifiedFact>[1],
  claimKey: string,
  kind: ClaimKind,
  text: string,
): VerifiedClaim | undefined {
  const fact = verifiedFact(lead, key);
  if (!fact?.sourceRecordId || !fact.verifiedAt || !text.trim()) return undefined;
  return {
    id: claimId(claimKey),
    key: claimKey,
    kind,
    text: text.trim(),
    sourceFactKeys: [key],
    sourceRecordIds: [fact.sourceRecordId],
    verifiedAt: isoVerifiedAt(fact.verifiedAt),
    freshnessDate: fact.verifiedAt.slice(0, 10),
  };
}

function splitServices(value: string) {
  return value.split(/[;|]/).map((item) => item.trim()).filter(Boolean);
}

function safeReviewHighlights(value: string) {
  try {
    const parsed: unknown = JSON.parse(value);
    if (!Array.isArray(parsed)) return [];
    return parsed.flatMap((item) => {
      if (!item || typeof item !== "object") return [];
      const author = "author" in item && typeof item.author === "string" ? item.author.trim() : "";
      const quote = "quote" in item && typeof item.quote === "string" ? item.quote.trim() : "";
      return author && quote ? [{ author, quote }] : [];
    }).slice(0, 6);
  } catch {
    return [];
  }
}

export function buildVerifiedClaimBundle(
  lead: Lead,
  renderContext: RenderContext,
  generatedAt = new Date().toISOString(),
) {
  const claims: VerifiedClaim[] = [];
  const add = (claim: VerifiedClaim | undefined) => {
    if (claim) claims.push(claim);
  };
  const businessName = verifiedFactValue(lead, "business_name");
  const category = verifiedFactValue(lead, "category");
  const phone = verifiedFactValue(lead, "phone");
  const email = verifiedFactValue(lead, "email");
  const serviceArea = verifiedFactValue(lead, "service_area") || verifiedFactValue(lead, "location");

  add(claimFromFact(lead, "business_name", "business_name", "identity", businessName));
  add(claimFromFact(lead, "category", "category_label", "identity", category));
  add(claimFromFact(lead, verifiedFactValue(lead, "service_area") ? "service_area" : "location", "service_area", "service_area", serviceArea));
  add(claimFromFact(lead, "phone", "phone", "contact", phone));
  add(claimFromFact(lead, "email", "email", "contact", email));

  splitServices(verifiedFactValue(lead, "services")).forEach((service, index) => {
    add(claimFromFact(lead, "services", `service_${index + 1}`, "service", service));
  });

  const phoneFact = verifiedFact(lead, "phone");
  const routeFact = verifiedFact(lead, "contact_route");
  if (phoneFact?.sourceRecordId && phoneFact.verifiedAt && routeFact?.sourceRecordId && routeFact.verifiedAt && phone) {
    claims.push({
      id: claimId("cta_call"),
      key: "cta_call",
      kind: "cta",
      text: `Call ${phone}`,
      sourceFactKeys: ["phone", "contact_route"],
      sourceRecordIds: [...new Set([phoneFact.sourceRecordId, routeFact.sourceRecordId])],
      verifiedAt: isoVerifiedAt(phoneFact.verifiedAt > routeFact.verifiedAt ? phoneFact.verifiedAt : routeFact.verifiedAt),
      freshnessDate: (phoneFact.verifiedAt > routeFact.verifiedAt ? phoneFact.verifiedAt : routeFact.verifiedAt).slice(0, 10),
    });
  }
  const emailFact = verifiedFact(lead, "email");
  if (emailFact?.sourceRecordId && emailFact.verifiedAt && routeFact?.sourceRecordId && routeFact.verifiedAt && email) {
    claims.push({
      id: claimId("cta_email"),
      key: "cta_email",
      kind: "cta",
      text: `Email ${email}`,
      sourceFactKeys: ["email", "contact_route"],
      sourceRecordIds: [...new Set([emailFact.sourceRecordId, routeFact.sourceRecordId])],
      verifiedAt: isoVerifiedAt(emailFact.verifiedAt > routeFact.verifiedAt ? emailFact.verifiedAt : routeFact.verifiedAt),
      freshnessDate: (emailFact.verifiedAt > routeFact.verifiedAt ? emailFact.verifiedAt : routeFact.verifiedAt).slice(0, 10),
    });
  }

  const rating = verifiedFactValue(lead, "google_rating");
  const reviewCount = verifiedFactValue(lead, "google_review_count");
  const ratingFact = verifiedFact(lead, "google_rating");
  const countFact = verifiedFact(lead, "google_review_count");
  if (rating && reviewCount && ratingFact?.sourceRecordId && ratingFact.verifiedAt && countFact?.sourceRecordId && countFact.verifiedAt) {
    claims.push({
      id: claimId("review_summary"),
      key: "review_summary",
      kind: "review_summary",
      text: `${rating} Google rating from ${reviewCount} reviews`,
      sourceFactKeys: ["google_rating", "google_review_count"],
      sourceRecordIds: [...new Set([ratingFact.sourceRecordId, countFact.sourceRecordId])],
      verifiedAt: isoVerifiedAt(ratingFact.verifiedAt > countFact.verifiedAt ? ratingFact.verifiedAt : countFact.verifiedAt),
      freshnessDate: (ratingFact.verifiedAt > countFact.verifiedAt ? ratingFact.verifiedAt : countFact.verifiedAt).slice(0, 10),
    });
  }

  const highlightsFact = verifiedFact(lead, "google_review_highlights");
  if (highlightsFact?.sourceRecordId && highlightsFact.verifiedAt) {
    safeReviewHighlights(highlightsFact.value).forEach((review, index) => {
      claims.push({
        id: claimId(`review_quote_${index + 1}`),
        key: `review_quote_${index + 1}`,
        kind: "review_quote",
        text: `“${review.quote}” Review by ${review.author}`,
        sourceFactKeys: ["google_review_highlights"],
        sourceRecordIds: [highlightsFact.sourceRecordId!],
        verifiedAt: isoVerifiedAt(highlightsFact.verifiedAt!),
        freshnessDate: highlightsFact.verifiedAt!.slice(0, 10),
      });
    });
  }

  const mediaFact = verifiedFact(lead, "business_media");
  if (mediaFact?.sourceRecordId && mediaFact.verifiedAt) {
    claims.push({
      id: claimId("media_disclosure"),
      key: "media_disclosure",
      kind: "disclosure",
      text: "Business-profile work image. Private review only; public use requires owner permission.",
      sourceFactKeys: ["business_media"],
      sourceRecordIds: [mediaFact.sourceRecordId],
      verifiedAt: isoVerifiedAt(mediaFact.verifiedAt),
      freshnessDate: mediaFact.verifiedAt.slice(0, 10),
    });
  }

  return claimBundleSchema.parse({
    bundleVersion: "2",
    leadId: lead.id,
    vertical: verticalForLead(lead),
    renderContext,
    generatedAt,
    claims,
  });
}

export function buildProspectEvidenceBundle(
  lead: Lead,
  media: MediaAsset[],
  renderContext: RenderContext = "private_review",
  generatedAt = new Date().toISOString(),
) {
  const claimBundle = buildVerifiedClaimBundle(lead, renderContext, generatedAt);
  const assets = media.map((asset) => mediaAssetSchema.parse(asset));
  return prospectEvidenceBundleSchema.parse({
    ...claimBundle,
    media: assets,
  });
}

export function compileConcept(
  lead: Lead,
  media: MediaAsset[],
  options: { renderContext?: RenderContext; recipeId?: string; generatedAt?: string } = {},
) {
  const bundle = buildProspectEvidenceBundle(
    lead,
    media,
    options.renderContext ?? "private_review",
    options.generatedAt,
  );
  return compilePreviewDocument(bundle, compilerRecipeRegistry, options.recipeId);
}
