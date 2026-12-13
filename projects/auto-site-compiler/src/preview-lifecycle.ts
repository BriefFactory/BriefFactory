export type PreviewLifecycleStatus = "draft" | "qa_failed" | "ready" | "approved" | "production" | "launched" | "expired" | "deleted";

export type PreviewLifecycleResult =
  | { state: "active" }
  | { state: "expired"; reason: string }
  | { state: "rejected"; reason: string }
  | { state: "revoked"; reason: string };

export function resolvePreviewLifecycle(
  project: { status: PreviewLifecycleStatus | string; previewExpiresAt: Date | null },
  now = new Date(),
): PreviewLifecycleResult {
  if (project.status === "deleted") return { state: "revoked", reason: "The private preview was revoked." };
  if (project.status === "qa_failed") return { state: "rejected", reason: "The private preview was rejected or failed QA." };
  if (project.status === "expired") return { state: "expired", reason: "The private preview is marked expired." };
  if (!(project.previewExpiresAt instanceof Date) || !Number.isFinite(project.previewExpiresAt.getTime()) || !Number.isFinite(now.getTime())) return { state: "expired", reason: "The private preview has no valid expiration or clock." };
  if (!["draft", "ready", "approved", "production", "launched"].includes(project.status)) return { state: "rejected", reason: "The private preview has an unknown status." };
  if (project.previewExpiresAt.getTime() <= now.getTime()) return { state: "expired", reason: "The private preview has expired." };
  return { state: "active" };
}

export function mayDecidePreview(
  project: { status: PreviewLifecycleStatus | string; previewExpiresAt: Date | null },
  now = new Date(),
) {
  const lifecycle = resolvePreviewLifecycle(project, now);
  return lifecycle.state === "active" && project.status === "ready";
}
