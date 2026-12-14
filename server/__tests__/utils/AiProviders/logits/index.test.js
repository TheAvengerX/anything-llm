jest.mock("../../../../models/telemetry", () => ({ Telemetry: {} }));
jest.mock("../../../../models/eventLogs", () => ({
  EventLogs: { logEvent: jest.fn() },
}));
jest.mock("../../../../utils/vectorStore/resetAllVectorStores", () => ({
  resetAllVectorStores: jest.fn(),
}));

const { LogitsLLM } = require("../../../../utils/AiProviders/logits");
const LogitsProvider = require("../../../../utils/agents/aibitat/providers/logits.js");
const { getCustomModels } = require("../../../../utils/helpers/customModels");
const { updateENV } = require("../../../../utils/helpers/updateENV");

const ORIGINAL_ENV = process.env;
const ORIGINAL_FETCH = global.fetch;

// Trimmed copies of the two public Logits model endpoints.
const V1_MODELS = {
  data: [
    { id: "deepseek/deepseek-v4.1-flash", context_window: 1048576 },
    { id: "moonshotai/kimi-k3.1-pro", context_window: 262144 },
  ],
};
const CATALOG = {
  data: [
    {
      id: "deepseek/deepseek-v4.1-flash",
      name: "DeepSeek: DeepSeek V4.1 Flash",
      input_modalities: [{ type: "text" }, { type: "image" }],
      output_modalities: [
        {
          type: "text",
          supported_parameters: {
            tools: { type: "boolean" },
            reasoning: { type: "boolean" },
          },
        },
      ],
    },
    {
      id: "example/text-only",
      name: "Example: Text Only",
      input_modalities: [{ type: "text" }],
      output_modalities: [{ type: "text", supported_parameters: {} }],
    },
  ],
};

function mockFetch() {
  global.fetch = jest.fn(async (url) => {
    const body =
      url === "https://api.logits.com/v1/models"
        ? V1_MODELS
        : url === "https://api.logits.com/models"
          ? CATALOG
          : null;
    if (!body) return { ok: false, statusText: "Not Found" };
    return { ok: true, json: async () => body };
  });
}

beforeEach(() => {
  process.env = { ...ORIGINAL_ENV, LOGITS_API_KEY: "test-key" };
  mockFetch();
});

afterEach(() => {
  process.env = ORIGINAL_ENV;
  global.fetch = ORIGINAL_FETCH;
  jest.restoreAllMocks();
});

describe("LogitsLLM", () => {
  it("refuses to start without an API key", () => {
    delete process.env.LOGITS_API_KEY;
    expect(() => new LogitsLLM()).toThrow("No Logits API key was set.");
  });

  it("falls back to the default model when none is set", () => {
    delete process.env.LOGITS_MODEL_PREF;
    expect(new LogitsLLM().model).toBe("deepseek/deepseek-v4.1-flash");
  });

  it("reads context windows from /v1/models", async () => {
    await LogitsLLM.cacheContextWindows(true);
    expect(LogitsLLM.promptWindowLimit("moonshotai/kimi-k3.1-pro")).toBe(
      262144
    );
    expect(LogitsLLM.promptWindowLimit("unknown/model")).toBe(128000);
  });

  it("reads tool, reasoning and vision support from the model catalog", async () => {
    const llm = new LogitsLLM(null, "deepseek/deepseek-v4.1-flash");
    expect(await llm.getModelCapabilities()).toEqual({
      tools: true,
      reasoning: true,
      imageGeneration: false,
      vision: true,
    });

    const textOnly = new LogitsLLM(null, "example/text-only");
    expect(await textOnly.getModelCapabilities()).toMatchObject({
      tools: false,
      reasoning: false,
      vision: false,
    });
  });

  it("reports unknown capabilities when the catalog cannot be read", async () => {
    global.fetch = jest.fn(async () => ({ ok: false, statusText: "Bad" }));
    jest.spyOn(console, "error").mockImplementation(() => {});
    const llm = new LogitsLLM(null, "deepseek/deepseek-v4.1-flash");
    expect((await llm.getModelCapabilities()).tools).toBe("unknown");
  });

  it("wraps reasoning_content in think tags on non-streamed replies", async () => {
    const llm = new LogitsLLM(null, "deepseek/deepseek-v4.1-flash");
    llm.openai = {
      chat: {
        completions: {
          create: jest.fn(async () => ({
            choices: [
              {
                message: {
                  role: "assistant",
                  content: "4",
                  reasoning_content: "2+2",
                },
              },
            ],
            usage: { prompt_tokens: 3, completion_tokens: 1, total_tokens: 4 },
          })),
        },
      },
    };
    const result = await llm.getChatCompletion(
      [{ role: "user", content: "2+2?" }],
      { temperature: 0.7 }
    );
    expect(result.textResponse).toBe("<think>2+2</think>4");
    expect(result.metrics.total_tokens).toBe(4);
  });

  it("sends image attachments as image_url parts", () => {
    const llm = new LogitsLLM(null, "deepseek/deepseek-v4.1-flash");
    const [, user] = llm.constructPrompt({
      userPrompt: "what is this?",
      attachments: [{ contentString: "data:image/png;base64,AAAA" }],
    });
    expect(user.content).toEqual([
      { type: "text", text: "what is this?" },
      {
        type: "image_url",
        image_url: { url: "data:image/png;base64,AAAA", detail: "auto" },
      },
    ]);
  });
});

describe("Logits model list", () => {
  it("lists models from the public catalog without an API key", async () => {
    const { models, error } = await getCustomModels("logits");
    expect(error).toBeNull();
    expect(models).toEqual([
      {
        id: "deepseek/deepseek-v4.1-flash",
        name: "DeepSeek: DeepSeek V4.1 Flash",
        organization: "deepseek",
      },
      {
        id: "example/text-only",
        name: "Example: Text Only",
        organization: "example",
      },
    ]);
  });
});

describe("Logits settings", () => {
  it("accepts logits as an LLM provider and saves its keys", async () => {
    const { error } = await updateENV({
      LLMProvider: "logits",
      LogitsApiKey: "lgts-test",
      LogitsModelPref: "moonshotai/kimi-k3.1-pro",
    });
    expect(error).toBe(false);
    expect(process.env.LLM_PROVIDER).toBe("logits");
    expect(process.env.LOGITS_API_KEY).toBe("lgts-test");
    expect(process.env.LOGITS_MODEL_PREF).toBe("moonshotai/kimi-k3.1-pro");
  });
});

describe("LogitsProvider (agents)", () => {
  it("uses native tool calling when the catalog reports tool support", async () => {
    const provider = new LogitsProvider({
      model: "deepseek/deepseek-v4.1-flash",
    });
    expect(await provider.supportsNativeToolCalling()).toBe(true);
  });

  it("falls back to UnTooled when the model has no tool support", async () => {
    const provider = new LogitsProvider({ model: "example/text-only" });
    expect(await provider.supportsNativeToolCalling()).toBe(false);
  });
});
