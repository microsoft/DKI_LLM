import { writeFileSync } from "node:fs";
import { Type } from "@earendil-works/pi-ai";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

/** Stop at a persisted tool-batch boundary so PerfRace can verify the workspace. */
export default function (pi: ExtensionAPI) {
  if (process.env.PERFRACE_PI_FINALIZE === "1") return;
  const marker = process.env.PERFRACE_PI_SUBMISSION_FILE;
  const segment = process.env.PERFRACE_PI_SEGMENT;
  if (!marker || !segment) throw new Error("Missing PerfRace submission configuration");
  const pending = new Set<string>();

  pi.registerTool({
    name: "submit",
    label: "Submit for verification",
    description: "Request official verification of the current candidate. Control returns after this tool batch; verification feedback arrives in the next continuation.",
    parameters: Type.Object({}),
    async execute(toolCallId) {
      pending.add(toolCallId);
      return {
        content: [{ type: "text", text: "Submission requested. This is not an official verification result." }],
        details: { perfraceSubmission: segment },
        terminate: true,
      };
    },
  });

  pi.on("turn_end", (event, ctx) => {
    const submitted = event.toolResults.filter(
      (result) => pending.has(result.toolCallId) && !result.isError,
    );
    if (!submitted.length) return;
    writeFileSync(marker, JSON.stringify({
      segment,
      messageEntryId: event.messageEntryId,
      toolResultEntryIds: event.toolResultEntryIds,
      toolCallIds: submitted.map((result) => result.toolCallId),
    }));
    // A submit-only batch terminates through its tool result. Mixed batches
    // finish every tool before cancellation prevents another provider request.
    if (submitted.length !== event.toolResults.length) ctx.abort();
  });
}
