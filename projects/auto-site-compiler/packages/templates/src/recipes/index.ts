import type { RecipeDefinition } from "@awb/schemas";
import { landscapingContainedProofV1 } from "./landscaping/contained-proof.v1";
import { mobileDetailingContainedProofV1 } from "./mobile-detailing/contained-proof.v1";
import { mobileDetailingRollingBayV1 } from "./mobile-detailing/rolling-bay.v1";

export {
  landscapingContainedProofV1,
  mobileDetailingContainedProofV1,
  mobileDetailingRollingBayV1,
};

export const compilerRecipeRegistry: RecipeDefinition[] = [
  mobileDetailingRollingBayV1,
  mobileDetailingContainedProofV1,
  landscapingContainedProofV1,
];

