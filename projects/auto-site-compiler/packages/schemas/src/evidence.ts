import { z } from "zod";

export const renderContextSchema = z.enum(["private_review", "public_promotion"]);
export type RenderContext = z.infer<typeof renderContextSchema>;

export const verticalSchema = z.enum(["mobile-detailing", "landscaping", "pressure-washing"]);
export type CompilerVertical = z.infer<typeof verticalSchema>;

export const claimKindSchema = z.enum([
  "identity",
  "contact",
  "service",
  "service_area",
  "price",
  "review_summary",
  "review_quote",
  "cta",
  "disclosure",
]);
export type ClaimKind = z.infer<typeof claimKindSchema>;

export const verifiedClaimSchema = z.object({
  id: z.string().regex(/^clm_[a-z0-9][a-z0-9_-]*$/),
  key: z.string().regex(/^[a-z0-9][a-z0-9_.-]*$/),
  kind: claimKindSchema,
  text: z.string().trim().min(1).max(500),
  sourceFactKeys: z.array(z.string().min(1)).min(1),
  sourceRecordIds: z.array(z.string().min(1)).min(1),
  verifiedAt: z.string().datetime({ offset: true }),
  freshnessDate: z.string().date(),
});
export type VerifiedClaim = z.infer<typeof verifiedClaimSchema>;

export const claimBundleSchema = z.object({
  bundleVersion: z.literal("2"),
  leadId: z.string().min(1),
  vertical: verticalSchema,
  renderContext: renderContextSchema,
  generatedAt: z.string().datetime({ offset: true }),
  claims: z.array(verifiedClaimSchema).min(1),
}).superRefine((bundle, context) => {
  const ids = new Set<string>();
  const keys = new Set<string>();
  for (const [index, claim] of bundle.claims.entries()) {
    if (ids.has(claim.id)) {
      context.addIssue({ code: "custom", path: ["claims", index, "id"], message: "Claim IDs must be unique." });
    }
    if (keys.has(claim.key)) {
      context.addIssue({ code: "custom", path: ["claims", index, "key"], message: "Claim keys must be unique." });
    }
    ids.add(claim.id);
    keys.add(claim.key);
  }
});
export type ClaimBundle = z.infer<typeof claimBundleSchema>;

export function claimByKey(claims: VerifiedClaim[], key: string) {
  return claims.find((claim) => claim.key === key);
}

export function claimIdsForKeys(claims: VerifiedClaim[], keys: string[]) {
  return keys.map((key) => {
    const claim = claimByKey(claims, key);
    if (!claim) throw new Error(`Missing verified claim: ${key}`);
    return claim.id;
  });
}

