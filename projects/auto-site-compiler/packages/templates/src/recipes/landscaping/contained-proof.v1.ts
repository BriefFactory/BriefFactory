import { defineRecipe } from "@awb/schemas";
import { compileContainedProofPlan, containedProofEligibility } from "../shared/contained-proof";

export const landscapingContainedProofV1 = defineRecipe({
  id: "landscaping.contained-proof.v1",
  vertical: "landscaping",
  mode: "render_enabled",
  eligibility(bundle) {
    return containedProofEligibility(bundle, "landscaping");
  },
  compile(bundle) {
    return compileContainedProofPlan(bundle, "landscaping.contained-proof.v1", "landscaping");
  },
});

