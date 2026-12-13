import { createHash, pbkdf2Sync, timingSafeEqual } from "node:crypto";

export const localSessionCookie = "awb_operator_session";
export const secureSessionCookie = "__Host-awb_operator_session";
export const localCsrfCookie = "awb_csrf";
export const secureCsrfCookie = "__Host-awb_csrf";

export type OperatorAuthConfig = {
  provider: "staging-password";
  appOrigin: string;
  operatorId: string;
  operatorName: string;
  passwordHash: string;
  secureCookies: boolean;
  sessionHours: number;
};

export type OperatorSession = {
  sessionId: string;
  id: string;
  name: string;
  role: "operator" | "viewer";
  expiresAt: Date;
};

export function sha256(value: string) {
  return createHash("sha256").update(value).digest("hex");
}

export function constantTimeEqual(left: string, right: string) {
  const leftBuffer = Buffer.from(left);
  const rightBuffer = Buffer.from(right);
  return leftBuffer.length === rightBuffer.length && timingSafeEqual(leftBuffer, rightBuffer);
}

export function createPasswordHash(password: string, salt: string, iterations = 310_000) {
  const digest = pbkdf2Sync(password, salt, iterations, 32, "sha256").toString("hex");
  return `pbkdf2-sha256$${iterations}$${salt}$${digest}`;
}

export function verifyPassword(password: string, encoded: string) {
  const [algorithm, iterationsText, salt, expectedHex] = encoded.split("$");
  const iterations = Number(iterationsText);
  if (algorithm !== "pbkdf2-sha256" || !salt || !expectedHex || !Number.isSafeInteger(iterations) || iterations < 210_000) return false;
  const actual = pbkdf2Sync(password, salt, iterations, expectedHex.length / 2, "sha256");
  const expected = Buffer.from(expectedHex, "hex");
  return actual.length === expected.length && timingSafeEqual(actual, expected);
}

export function isPasswordHashValid(encoded: string | undefined) {
  if (!encoded) return false;
  const [algorithm, iterationsText, salt, expectedHex] = encoded.split("$");
  const iterations = Number(iterationsText);
  return algorithm === "pbkdf2-sha256"
    && Number.isSafeInteger(iterations)
    && iterations >= 210_000
    && Boolean(salt)
    && /^[0-9a-f]{64}$/i.test(expectedHex ?? "");
}

function normalizePasswordHash(encoded: string | undefined) {
  if (!encoded) return encoded;
  if (encoded.startsWith("base64:")) {
    try {
      return Buffer.from(encoded.slice("base64:".length), "base64").toString("utf8");
    } catch {
      return encoded;
    }
  }
  return encoded.replaceAll("\\$", "$");
}

export function operatorAuthConfig(env: Record<string, string | undefined> = process.env):
  | { ok: true; config: OperatorAuthConfig }
  | { ok: false; missing: string[] } {
  const required = ["APP_ENV", "OPERATOR_AUTH_PROVIDER", "APP_ORIGIN", "OPERATOR_AUTH_USER_ID", "OPERATOR_AUTH_NAME", "OPERATOR_AUTH_PASSWORD_HASH"];
  const missing = required.filter((key) => !env[key]?.trim());
  const provider = env.OPERATOR_AUTH_PROVIDER;
  const passwordHash = normalizePasswordHash(env.OPERATOR_AUTH_PASSWORD_HASH);
  if (provider && provider !== "staging-password") missing.push("OPERATOR_AUTH_PROVIDER=staging-password");
  if (passwordHash && !isPasswordHashValid(passwordHash)) missing.push("OPERATOR_AUTH_PASSWORD_HASH(valid PBKDF2 hash)");
  const appOrigin = env.APP_ORIGIN;
  try {
    if (appOrigin && new URL(appOrigin).origin !== appOrigin) missing.push("APP_ORIGIN(origin-only)");
  } catch {
    missing.push("APP_ORIGIN(valid URL)");
  }
  const secureCookies = env.OPERATOR_AUTH_SECURE_COOKIES === "true";
  if (env.APP_ENV && env.APP_ENV !== "local" && (!secureCookies || !appOrigin?.startsWith("https://"))) missing.push("HTTPS secure cookies");
  const sessionHours = Number(env.OPERATOR_SESSION_HOURS ?? 8);
  if (!Number.isFinite(sessionHours) || sessionHours <= 0 || sessionHours > 24) missing.push("OPERATOR_SESSION_HOURS(0-24)");
  if (missing.length) return { ok: false, missing: [...new Set(missing)] };
  return {
    ok: true,
    config: {
      provider: "staging-password",
      appOrigin: appOrigin as string,
      operatorId: env.OPERATOR_AUTH_USER_ID as string,
      operatorName: env.OPERATOR_AUTH_NAME as string,
      passwordHash: passwordHash as string,
      secureCookies,
      sessionHours,
    },
  };
}

export function sessionCookieName(secure: boolean) {
  return secure ? secureSessionCookie : localSessionCookie;
}

export function csrfCookieName(secure: boolean) {
  return secure ? secureCsrfCookie : localCsrfCookie;
}

export function cookieValue(header: string | null, name: string) {
  if (!header) return undefined;
  return header.split(";").map((part) => part.trim()).find((part) => part.startsWith(`${name}=`))?.slice(name.length + 1);
}

export function hasValidMutationOrigin(request: Request, appOrigin: string) {
  const origin = request.headers.get("origin");
  return Boolean(origin && origin === appOrigin && new URL(request.url).origin === appOrigin);
}

export function safeReturnPath(value: string | null | undefined) {
  if (!value?.startsWith("/") || value.startsWith("//") || /[\\\u0000-\u001f\u007f]/.test(value)) return "/";
  const url = new URL(value, "https://operator.invalid");
  return url.origin === "https://operator.invalid" ? url.pathname + url.search + url.hash : "/";
}

export const loginThrottle = { maxFailures: 5, windowMs: 15 * 60_000, lockMs: 15 * 60_000 } as const;

export function loginClientKey(request: Request) {
  const forwarded = request.headers.get("cf-connecting-ip") ?? request.headers.get("x-forwarded-for")?.split(",")[0]?.trim() ?? "unknown";
  return sha256(`operator-login:${forwarded}`);
}
