import { createResearchLead, qualificationFor, type FactKey, type Lead } from "./index";

function seeded(
  id: string,
  values: Parameters<typeof createResearchLead>[0],
  verified: FactKey[],
  stage: Lead["pipelineStage"],
  optionalValues: Partial<Record<FactKey, string>> = {},
): Lead {
  const base = createResearchLead(values);
  const facts = base.facts.map((fact) => verified.includes(fact.key) ? {
    ...fact,
    value: optionalValues[fact.key] ?? (["active", "not_permanently_closed"].includes(fact.key) ? "true" : fact.value),
    verified: true,
    verifiedBy: "seed-operator",
    verifiedAt: "2026-07-21",
  } : fact);
  const draft = { ...base, id, facts, pipelineStage: stage };
  const qualification = qualificationFor(draft);
  return { ...draft, qualificationScore: qualification.score, qualificationReason: qualification.reason, lastVerified: "2026-07-21" };
}
export const seedLeads: Lead[] = [
  seeded(
    "fictional-shine",
    { businessName: "Blue Ridge Shine Mobile Detailing", category: "Mobile auto detailing", city: "Manassas", state: "VA", phone: "(555) 010-0142", email: "hello@blueridgeshine.example", services: "exterior wash; interior detailing; paint enhancement", websiteStatus: "social_only", sourceType: "operator_entry", isFictional: true },
    ["business_name", "category", "phone", "email", "contact_route", "services", "service_details", "pricing", "business_hours", "location", "service_area", "website_status", "active", "not_permanently_closed"],
    "qualified",
    {
      service_details: JSON.stringify([
        { name: "exterior wash", summary: "A focused exterior clean for bodywork, glass, wheels, and tires.", inclusions: ["Bodywork wash", "Exterior glass", "Wheels and tires"] },
        { name: "interior detailing", summary: "A deeper cabin clean for seats, carpets, trim, and touchpoints.", inclusions: ["Interior vacuum", "Carpet and seat cleaning", "Dashboard and trim"] },
        { name: "paint enhancement", summary: "A single-stage polishing option intended to improve gloss and finish.", inclusions: ["Surface preparation", "Single-stage machine polish", "Finish inspection"] },
      ]),
      pricing: JSON.stringify({
        "exterior wash": "From $85",
        "interior detailing": "From $165",
        "paint enhancement": "From $245",
      }),
      business_hours: JSON.stringify([
        "Monday–Friday · 8:00 AM–6:00 PM",
        "Saturday · 8:00 AM–4:00 PM",
      ]),
      service_area: "Manassas, VA",
    },
  ),
  seeded("fictional-lane", { businessName: "Cedar Lane Auto Care", category: "Mobile auto detailing", city: "Woodbridge", state: "VA", phone: "(555) 010-0188", email: "team@cedarlane.example", services: "wash and wax", websiteStatus: "none", sourceType: "operator_entry", isFictional: true }, ["business_name", "category", "phone", "location"], "researching"),
  seeded("fictional-suds", { businessName: "Sunbeam Suds Detail Co.", category: "Mobile auto detailing", city: "Gainesville", state: "VA", phone: "(555) 010-0161", services: "full detailing", websiteStatus: "modern", sourceType: "operator_entry", isFictional: true }, ["business_name", "category", "phone", "location", "website_status", "active", "not_permanently_closed"], "rejected"),
];
