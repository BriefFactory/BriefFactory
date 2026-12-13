import { defineRecipe } from "@awb/schemas";
import { compileContainedProofPlan, containedProofEligibility } from "../shared/contained-proof";

export const mobileDetailingContainedProofV1 = defineRecipe({
  id: "mobile-detailing.contained-proof.v1",
  vertical: "mobile-detailing",
  mode: "render_enabled",
  eligibility(bundle) {
    return containedProofEligibility(bundle, "mobile-detailing");
  },
  compile(bundle) {
    return compileContainedProofPlan(bundle, "mobile-detailing.contained-proof.v1", "mobile-detailing");
  },
});

