import { z } from "zod";

export * from "./evidence";
export * from "./media";
export * from "./recipe";
export * from "./compiled-site";
export * from "./compiler";

export const pipelineStages = ["discovered", "researching", "qualified", "rejected", "concept_generating", "qa_failed", "concept_ready", "outreach_approved", "draft_created", "contacted", "replied", "meeting_requested", "won", "lost", "production_build", "launched", "care_plan_active"] as const;
export const factKeys = [
  "business_name",
  "category",
  "phone",
  "email",
  "contact_route",
  "services",
  "service_details",
  "additional_services",
  "pricing",
  "business_hours",
  "location",
  "service_area",
  "website_status",
  "active",
  "not_permanently_closed",
  "brand_logo",
  "brand_tagline",
  "business_media",
  "google_rating",
  "google_review_count",
  "google_review_highlights",
] as const;
export type FactKey = typeof factKeys[number];

export const sourceRecordSchema = z.object({ id: z.string(), sourceType: z.enum(["operator_entry", "csv_import", "public_website", "public_profile"]), sourceUrl: z.string().url().optional(), rawSnapshotPath: z.string().min(1).optional(), retrievedAt: z.string(), retentionNote: z.string(), checksum: z.string() });
export const businessFactSchema = z.object({ key: z.enum(factKeys), value: z.string(), sourceRecordId: z.string().optional(), verified: z.boolean(), verifiedBy: z.string().optional(), verifiedAt: z.string().optional() });
export const leadSchema = z.object({
  id: z.string(), businessName: z.string().min(1), category: z.string().min(1), city: z.string().min(1), state: z.string().min(2).max(2),
  phone: z.string().optional(), email: z.string().email().optional(), websiteStatus: z.enum(["none", "broken", "parked", "social_only", "modern"]),
  qualificationScore: z.number().int().min(0).max(100), qualificationReason: z.string(), pipelineStage: z.enum(pipelineStages),
  facts: z.array(businessFactSchema), sourceRecords: z.array(sourceRecordSchema), lastVerified: z.string().optional(), isFictional: z.boolean(),
});
export type Lead = z.infer<typeof leadSchema>;
export type SourceRecord = z.infer<typeof sourceRecordSchema>;
export type BusinessFact = z.infer<typeof businessFactSchema>;

const requiredFacts: FactKey[] = ["business_name", "category", "phone", "contact_route", "services", "location", "website_status", "active", "not_permanently_closed"];
export function verifiedFact(lead: Lead, key: FactKey) {
  const sourceIds = new Set(lead.sourceRecords.map((source) => source.id));
  return lead.facts.find((fact) =>
    fact.key === key
    && fact.verified
    && Boolean(fact.value.trim())
    && Boolean(fact.sourceRecordId && sourceIds.has(fact.sourceRecordId))
    && Boolean(fact.verifiedBy?.trim())
    && Boolean(fact.verifiedAt?.trim())
  );
}
export function verifiedFactValue(lead: Lead, key: FactKey) { return verifiedFact(lead, key)?.value.trim() ?? ""; }
export function verifiedFactKeys(lead: Lead) { return factKeys.filter((key) => Boolean(verifiedFact(lead, key))); }
export function missingRequiredFacts(lead: Lead) { const verified = new Set(verifiedFactKeys(lead)); return requiredFacts.filter((key) => !verified.has(key)); }
function normalized(value: string | undefined) { return (value ?? "").trim().replace(/\s+/g, " ").toLowerCase(); }
export function sourceDriftIssues(lead: Lead) {
  const comparisons: Array<[FactKey, string | undefined]> = [
    ["business_name", lead.businessName],
    ["category", lead.category],
    ["phone", lead.phone],
    ["location", `${lead.city}, ${lead.state}`],
    ["website_status", lead.websiteStatus],
  ];
  return comparisons.flatMap(([key, topLevel]) => {
    const factValue = verifiedFactValue(lead, key);
    if (!factValue && !topLevel) return [];
    return normalized(factValue) === normalized(topLevel) ? [] : [`${key} differs from its verified fact`];
  });
}
export function hasDisqualifier(lead: Lead) { return lead.websiteStatus === "modern" || verifiedFactValue(lead, "not_permanently_closed").toLowerCase() === "false"; }
export function qualificationFor(lead: Lead) {
  const verified = new Set(verifiedFactKeys(lead));
  const score = Math.min(100, (verified.has("active") ? 15 : 0) + (verified.has("phone") && verified.has("contact_route") ? 15 : 0) + (["none", "broken", "parked", "social_only"].includes(lead.websiteStatus) ? 20 : 0) + (verified.has("services") ? 15 : 0) + (verified.has("business_name") && verified.has("location") ? 15 : 0) + (lead.sourceRecords.length ? 10 : 0) + (verified.has("not_permanently_closed") ? 10 : 0));
  const reasons = [verified.has("active") ? "active evidence" : "no active evidence", lead.sourceRecords.length ? `${lead.sourceRecords.length} source record${lead.sourceRecords.length === 1 ? "" : "s"}` : "no source record", missingRequiredFacts(lead).length ? `missing ${missingRequiredFacts(lead).length} required fact${missingRequiredFacts(lead).length === 1 ? "" : "s"}` : "required facts verified"];
  if (hasDisqualifier(lead)) reasons.push(lead.websiteStatus === "modern" ? "modern website disqualifies" : "permanently closed disqualifies");
  return { score: hasDisqualifier(lead) ? Math.min(score, 25) : score, reason: reasons.join(" · ") };
}
export function mayGenerateConcept(lead: Lead) { return !hasDisqualifier(lead) && sourceDriftIssues(lead).length === 0 && lead.qualificationScore >= 60 && missingRequiredFacts(lead).length === 0 && lead.pipelineStage === "qualified"; }

export const csvHeaders = ["business_name", "category", "city", "state", "website_status", "phone", "email", "services", "source_url"] as const;
export function parseLeadCsv(text: string) {
  // ponytail: simple unquoted CSV only; add a CSV library if quoted imports are required.
  if (text.includes('"')) return { leads: [], errors: ["Quoted CSV fields are not supported."] };
  const [headerLine, ...rows] = text.trim().split(/\r?\n/).filter(Boolean);
  if (!headerLine) return { leads: [], errors: ["CSV is empty."] };
  const headers = headerLine.split(",").map((item) => item.trim().toLowerCase());
  if (new Set(headers).size !== headers.length) return { leads: [], errors: ["Duplicate CSV columns are not supported."] };
  const required = ["business_name", "category", "city", "state", "website_status"];
  const absent = required.filter((header) => !headers.includes(header));
  if (absent.length) return { leads: [], errors: [`Missing required columns: ${absent.join(", ")}.`] };
  const errors: string[] = []; const leads: Omit<Lead, "id">[] = [];
  rows.forEach((row, index) => { const values = row.split(",").map((item) => item.trim()); const get = (key: string) => values[headers.indexOf(key)] ?? ""; const websiteStatus = get("website_status"); if (!(["none", "broken", "parked", "social_only", "modern"] as string[]).includes(websiteStatus)) { errors.push(`Row ${index + 2}: invalid website_status.`); return; } if (get("state").length !== 2) { errors.push(`Row ${index + 2}: state must be two letters.`); return; } const sourceUrl = get("source_url"); if (sourceUrl && !/^https?:\/\//.test(sourceUrl)) { errors.push(`Row ${index + 2}: source_url must start with http:// or https://.`); return; } leads.push(createResearchLead({ businessName: get("business_name"), category: get("category"), city: get("city"), state: get("state").toUpperCase(), phone: get("phone") || undefined, email: get("email") || undefined, services: get("services"), websiteStatus: websiteStatus as Lead["websiteStatus"], sourceUrl: sourceUrl || undefined, sourceType: "csv_import", isFictional: false })); });
  return { leads, errors };
}
export function createResearchLead(input: { businessName: string; category: string; city: string; state: string; phone?: string; email?: string; services: string; websiteStatus: Lead["websiteStatus"]; sourceUrl?: string; sourceType: SourceRecord["sourceType"]; isFictional: boolean }): Omit<Lead, "id"> {
  const source: SourceRecord = { id: "source-pending", sourceType: input.sourceType, sourceUrl: input.sourceUrl, retrievedAt: new Date().toISOString().slice(0, 10), retentionNote: "Operator-provided information; retention must be reviewed before production use.", checksum: "pending-local-persistence" };
  const fact = (key: FactKey, value: string): BusinessFact => ({ key, value, sourceRecordId: source.id, verified: false });
  const lead: Lead = { id: "lead-pending", businessName: input.businessName, category: input.category, city: input.city, state: input.state, phone: input.phone, email: input.email, websiteStatus: input.websiteStatus, qualificationScore: 0, qualificationReason: "Awaiting fact verification.", pipelineStage: "researching", facts: [fact("business_name", input.businessName), fact("category", input.category), fact("phone", input.phone ?? ""), fact("email", input.email ?? ""), fact("contact_route", input.email ? "email" : input.phone ? "phone" : ""), fact("services", input.services), fact("service_details", ""), fact("additional_services", ""), fact("pricing", ""), fact("business_hours", ""), fact("location", `${input.city}, ${input.state}`), fact("service_area", ""), fact("website_status", input.websiteStatus), fact("active", ""), fact("not_permanently_closed", ""), fact("brand_logo", ""), fact("brand_tagline", ""), fact("business_media", ""), fact("google_rating", ""), fact("google_review_count", ""), fact("google_review_highlights", "")], sourceRecords: [source], isFictional: input.isFictional };
  const qualification = qualificationFor(lead); const { id: _id, ...result } = { ...lead, qualificationScore: qualification.score, qualificationReason: qualification.reason }; return result;
}
