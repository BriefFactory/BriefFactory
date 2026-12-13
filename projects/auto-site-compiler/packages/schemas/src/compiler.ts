import { compiledPreviewDocumentSchema, type CompiledPreviewDocument } from "./compiled-site";
import type { ProspectEvidenceBundle, RecipeDefinition } from "./recipe";

export type RecipeEligibilityReport = {
  recipeId: string;
  vertical: ProspectEvidenceBundle["vertical"];
  mode: RecipeDefinition["mode"];
  renderable: boolean;
  eligible: boolean;
  score?: number;
  notes: string[];
  failClosedReasons: string[];
};

function recipeVersion(recipeId: string) {
  const match = recipeId.match(/\.v(\d+)$/);
  if (!match) throw new Error(`Recipe ID has no version: ${recipeId}`);
  return Number(match[1]);
}

export function evaluateRecipeRegistry(
  bundle: ProspectEvidenceBundle,
  registry: RecipeDefinition[],
): RecipeEligibilityReport[] {
  return registry
    .filter((recipe) => recipe.vertical === bundle.vertical)
    .map((recipe) => {
      const result = recipe.eligibility(bundle);
      const modeReason = recipe.mode === "eligibility_only"
        ? [`${recipe.id} is eligibility-only and cannot create a site version.`]
        : [];
      return {
        recipeId: recipe.id,
        vertical: recipe.vertical,
        mode: recipe.mode,
        renderable: recipe.mode === "render_enabled" && Boolean(recipe.compile),
        eligible: result.ok,
        ...(result.ok ? { score: result.score } : {}),
        notes: result.ok ? result.notes : [],
        failClosedReasons: [
          ...(result.ok ? [] : result.reasons),
          ...modeReason,
          ...(!recipe.compile && recipe.mode === "render_enabled"
            ? [`${recipe.id} has no compiler implementation.`]
            : []),
        ],
      };
    });
}

export function compilePreviewDocument(
  bundle: ProspectEvidenceBundle,
  registry: RecipeDefinition[],
  requestedRecipeId?: string,
): CompiledPreviewDocument {
  const candidates = registry
    .filter((recipe) => recipe.vertical === bundle.vertical)
    .map((recipe) => ({ recipe, result: recipe.eligibility(bundle) }));

  const requested = requestedRecipeId
    ? candidates.find((candidate) => candidate.recipe.id === requestedRecipeId)
    : undefined;

  if (requestedRecipeId && !requested) {
    throw new Error(`Unknown recipe for ${bundle.vertical}: ${requestedRecipeId}`);
  }
  if (requested && !requested.result.ok) {
    throw new Error(`Requested recipe ${requestedRecipeId} is not eligible: ${requested.result.reasons.join("; ")}`);
  }
  if (requested?.recipe.mode === "eligibility_only" || (requested && !requested.recipe.compile)) {
    throw new Error(`Requested recipe ${requestedRecipeId} is eligibility-only and cannot render.`);
  }

  const eligible = candidates
    .filter((candidate) => candidate.result.ok && candidate.recipe.mode === "render_enabled" && candidate.recipe.compile)
    .sort((a, b) => {
      const aScore = a.result.ok ? a.result.score : 0;
      const bScore = b.result.ok ? b.result.score : 0;
      return bScore - aScore || a.recipe.id.localeCompare(b.recipe.id);
    });

  const chosen = requested ?? eligible[0];
  if (!chosen || !chosen.result.ok || !chosen.recipe.compile) {
    const failClosedReasons = candidates.flatMap((candidate) =>
      candidate.result.ok
        ? candidate.recipe.mode === "eligibility_only"
          ? [`${candidate.recipe.id}: recipe is eligibility-only`]
          : []
        : candidate.result.reasons.map((reason) => `${candidate.recipe.id}: ${reason}`),
    );
    return compiledPreviewDocumentSchema.parse({
      documentKind: "compiled_recipe_v2",
      documentVersion: "2",
      rendererVersion: "compiled-preview-v1",
      state: "blocked",
      leadId: bundle.leadId,
      vertical: bundle.vertical,
      renderContext: bundle.renderContext,
      claims: bundle.claims,
      media: bundle.media,
      failClosedReasons: failClosedReasons.length ? failClosedReasons : ["No render-enabled recipe is eligible."],
    });
  }

  const plan = chosen.recipe.compile(bundle);
  return compiledPreviewDocumentSchema.parse({
    documentKind: "compiled_recipe_v2",
    documentVersion: "2",
    rendererVersion: "compiled-preview-v1",
    state: "ready",
    leadId: bundle.leadId,
    vertical: bundle.vertical,
    renderContext: bundle.renderContext,
    recipeId: chosen.recipe.id,
    recipeVersion: recipeVersion(chosen.recipe.id),
    claims: bundle.claims,
    media: bundle.media,
    artDirectionPlan: plan,
    failClosedReasons: [],
  });
}
