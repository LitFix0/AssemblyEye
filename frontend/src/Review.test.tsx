import { fireEvent, render, screen, waitFor, within } from "@testing-library/react";
import App from "./App";
import type { InspectionList, InspectionResponse, InspectionSummary, ProductInfo } from "./types";

const PRODUCTS: ProductInfo[] = [
  { product: "screw_bag", spec_version: "0.2", description: "", weights_present: true, detector_loaded: false },
];

const row = (n: number, over: Partial<InspectionSummary> = {}): InspectionSummary => ({
  inspection_id: n.toString(16).padStart(32, "0"), created_at: "2026-01-10T12:00:00Z", product: "screw_bag",
  spec_version: "0.2", status: "PASS", image_name: `img${n}.png`, detector: "fake", finding_codes: [], total_ms: 120.4,
  latest_review: null, ...over,
});

const detail = (r: InspectionSummary): InspectionResponse => ({
  inspection_id: r.inspection_id, created_at: r.created_at,
  result: { product: r.product, spec_version: "0.2", status: r.status, image: { name: r.image_name, width: 4, height: 3 },
            detections: [], findings: [], detector: "fake", components: [] },
  evidence: { original_url: `/inspections/${r.inspection_id}/original`, annotated_url: `/inspections/${r.inspection_id}/annotated` },
  timings_ms: { total: 5 },
});

const list = (items: InspectionSummary[], total = items.length, offset = 0): InspectionList => ({ items, total, limit: 20, offset });
const json = (body: unknown, status = 200) => new Response(JSON.stringify(body), { status });

type Handler = (url: URL, init?: RequestInit) => Response | Promise<Response>;
let calls: { url: URL; method: string }[];

function mockApi(onList: Handler, extra: Record<string, Handler> = {}) {
  calls = [];
  vi.stubGlobal("fetch", vi.fn((input: string, init?: RequestInit) => {
    const url = new URL(input, "http://x");
    calls.push({ url, method: init?.method ?? "GET" });
    if (url.pathname === "/products") return Promise.resolve(json(PRODUCTS));
    if (url.pathname === "/inspections" && (init?.method ?? "GET") === "GET") return Promise.resolve(onList(url, init));
    const h = extra[`${init?.method ?? "GET"} ${url.pathname}`];
    if (!h) throw new Error(`unexpected fetch ${init?.method ?? "GET"} ${input}`);
    return Promise.resolve(h(url, init));
  }));
}

async function openHistory() {
  render(<App />);
  await screen.findByRole("option", { name: "screw_bag" });
  fireEvent.click(screen.getByRole("button", { name: "History" }));
}
const listCalls = () => calls.filter((c) => c.url.pathname === "/inspections" && c.method === "GET");

afterEach(() => vi.unstubAllGlobals());

describe("Human review", () => {
  const r = row(7, { status: "REVIEW", finding_codes: ["UNCERTAIN_PART"] });
  const review = { review_id: "r1", inspection_id: r.inspection_id, created_at: "2026-01-10T13:00:00Z",
                   decision: "confirm_fail", reviewer: "Asha", note: "washer missing" };

  it("shows 'awaiting review' for an unreviewed REVIEW row and the decision once reviewed", async () => {
    mockApi(() => json(list([r, row(8, { status: "REVIEW", latest_review: "confirm_pass" }), row(9)])));
    await openHistory();
    await screen.findByText("img7.png");
    expect(screen.getByText("awaiting review")).toBeInTheDocument();
    expect(screen.getByText("Reviewer: OK")).toBeInTheDocument();
  });

  it("offers the review form only for REVIEW results", async () => {
    const pass = row(10);
    mockApi(() => json(list([pass])), {
      [`GET /inspections/${pass.inspection_id}`]: () => json(detail(pass)),
    });
    await openHistory();
    fireEvent.click(await screen.findByRole("button", { name: "View img10.png" }));
    await screen.findByRole("status");
    expect(screen.queryByRole("region", { name: "Human review" })).not.toBeInTheDocument();
  });

  it("saves a review, trims the reviewer, lists it and refreshes the table", async () => {
    let saved: unknown = null;
    let reviews: unknown[] = [];
    mockApi(() => json(list([{ ...r, latest_review: saved ? "confirm_fail" : null }])), {
      [`GET /inspections/${r.inspection_id}`]: () => json(detail(r)),
      [`GET /inspections/${r.inspection_id}/reviews`]: () => json(reviews),
      [`POST /inspections/${r.inspection_id}/review`]: (_u, init) => {
        saved = JSON.parse(String(init?.body));
        reviews = [review];
        return json(review, 201);
      },
    });
    await openHistory();
    fireEvent.click(await screen.findByRole("button", { name: "View img7.png" }));
    const panel = await screen.findByRole("region", { name: "Human review" });
    expect(within(panel).getByRole("button", { name: "Save review" })).toBeDisabled();   // reviewer is required
    fireEvent.change(within(panel).getByLabelText("Decision"), { target: { value: "confirm_fail" } });
    fireEvent.change(within(panel).getByLabelText("Reviewer"), { target: { value: "  Asha " } });
    fireEvent.change(within(panel).getByLabelText("Note"), { target: { value: "washer missing" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Save review" }));
    expect(await within(panel).findByText(/washer missing/)).toBeInTheDocument();
    expect(saved).toEqual({ decision: "confirm_fail", reviewer: "Asha", note: "washer missing" });
    expect(await screen.findByText("Reviewer: defect", { selector: "td" })).toBeInTheDocument();  // table refreshed
  });

  it("shows the API's error when saving fails and keeps the form", async () => {
    mockApi(() => json(list([r])), {
      [`GET /inspections/${r.inspection_id}`]: () => json(detail(r)),
      [`GET /inspections/${r.inspection_id}/reviews`]: () => json([]),
      [`POST /inspections/${r.inspection_id}/review`]: () =>
        json({ error: { code: "not_reviewable", message: "only REVIEW inspections can be reviewed" } }, 409),
    });
    await openHistory();
    fireEvent.click(await screen.findByRole("button", { name: "View img7.png" }));
    const panel = await screen.findByRole("region", { name: "Human review" });
    fireEvent.change(within(panel).getByLabelText("Reviewer"), { target: { value: "Asha" } });
    fireEvent.click(within(panel).getByRole("button", { name: "Save review" }));
    expect(await within(panel).findByRole("alert")).toHaveTextContent("not_reviewable");
    expect(within(panel).getByLabelText("Reviewer")).toHaveValue("Asha");
  });

  it("sends the reviewed filter", async () => {
    mockApi(() => json(list([])));
    await openHistory();
    await screen.findByText(/no inspections match/i);
    fireEvent.change(screen.getByLabelText("Reviewed"), { target: { value: "false" } });
    fireEvent.click(screen.getByRole("button", { name: "Apply" }));
    await waitFor(() => expect(listCalls().length).toBe(2));
    expect(listCalls()[1].url.searchParams.get("reviewed")).toBe("false");
  });
});