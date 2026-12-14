const { NativeEmbedder } = require("../../EmbeddingEngines/native");
const {
  LLMPerformanceMonitor,
} = require("../../helpers/chat/LLMPerformanceMonitor");
const {
  handleDefaultStreamResponseV2,
  formatChatHistory,
  extractReasoningContent,
} = require("../../helpers/chat/responses");
const {
  temperatureParam,
} = require("../../agents/aibitat/providers/helpers/tooled");
const { ContextWindowCache } = require("../../helpers/contextWindowCache");

const LOGITS_BASE_URL = "https://api.logits.com/v1";

class LogitsLLM {
  static defaultModel = "deepseek/deepseek-v4.1-flash";

  constructor(embedder = null, modelPreference = null) {
    const { OpenAI: OpenAIApi } = require("openai");
    if (!process.env.LOGITS_API_KEY)
      throw new Error("No Logits API key was set.");

    this.className = "LogitsLLM";
    this.openai = new OpenAIApi({
      baseURL: LOGITS_BASE_URL,
      apiKey: process.env.LOGITS_API_KEY,
    });
    this.model =
      modelPreference ||
      process.env.LOGITS_MODEL_PREF ||
      LogitsLLM.defaultModel;
    this.embedder = embedder ?? new NativeEmbedder();

    // Limits are resolved in assertModelContextLimits; start the lookup now.
    this.limits = null;
    LogitsLLM.contextWindows.ensure(this.model);
    this.#log(`Initialized with model: ${this.model}`);
  }

  #log(text, ...args) {
    console.log(`\x1b[36m[${this.className}]\x1b[0m ${text}`, ...args);
  }

  static #slog(text, ...args) {
    console.log(`\x1b[36m[LogitsLLM]\x1b[0m ${text}`, ...args);
  }

  async assertModelContextLimits() {
    if (this.limits !== null) return;
    await LogitsLLM.contextWindows.ensure(this.model);
    this.limits = {
      history: this.promptWindowLimit() * 0.15,
      system: this.promptWindowLimit() * 0.15,
      user: this.promptWindowLimit() * 0.7,
    };
  }

  /**
   * The Logits /v1/models endpoint is public and reports a context_window
   * for every model.
   * @see ContextWindowCache
   */
  static contextWindows = new ContextWindowCache({
    fetchAll: async () => {
      const res = await fetch(`${LOGITS_BASE_URL}/models`);
      if (!res.ok) throw new Error(`Logits:/models ${res.statusText}`);

      const { data: models = [] } = await res.json();
      const limits = {};
      for (const model of models) limits[model.id] = model.context_window;
      return limits;
    },
    log: (...args) => LogitsLLM.#slog(...args),
  });

  /**
   * Refresh the context windows of every available model.
   * @param {boolean} force - Refresh even if the cached inventory has not expired.
   * @returns {Promise<void>}
   */
  static async cacheContextWindows(force = false) {
    await LogitsLLM.contextWindows.refresh({ force });
  }

  #appendContext(contextTexts = []) {
    if (!contextTexts || !contextTexts.length) return "";
    return (
      "\nContext:\n" +
      contextTexts
        .map((text, i) => {
          return `[CONTEXT ${i}]:\n${text}\n[END CONTEXT ${i}]\n\n`;
        })
        .join("")
    );
  }

  streamingEnabled() {
    return "streamGetChatCompletion" in this;
  }

  static promptWindowLimit(modelName) {
    if (LogitsLLM.contextWindows.size === 0) {
      this.#slog(
        "No context windows cached - Context window may be inaccurately reported."
      );
      return 128000;
    }
    return Number(LogitsLLM.contextWindows.get(modelName)) || 128000;
  }

  promptWindowLimit() {
    return this.constructor.promptWindowLimit(this.model);
  }

  // The available models are surfaced to the UI via the customModels helper,
  // so we only need to ensure a model is present here.
  async isValidChatCompletionModel(_modelName = "") {
    return true;
  }

  /**
   * Generates appropriate content array for a message + attachments.
   * @param {{userPrompt:string, attachments: import("../../helpers").Attachment[]}}
   * @returns {string|object[]}
   */
  #generateContent({ userPrompt, attachments = [] }) {
    if (!attachments.length) return userPrompt;

    const content = [{ type: "text", text: userPrompt }];
    for (let attachment of attachments) {
      content.push({
        type: "image_url",
        image_url: {
          url: attachment.contentString,
          detail: "auto",
        },
      });
    }
    return content.flat();
  }

  constructPrompt({
    systemPrompt = "",
    contextTexts = [],
    chatHistory = [],
    userPrompt = "",
    attachments = [],
  }) {
    const prompt = {
      role: "system",
      content: `${systemPrompt}${this.#appendContext(contextTexts)}`,
    };
    return [
      prompt,
      ...formatChatHistory(chatHistory, this.#generateContent),
      {
        role: "user",
        content: this.#generateContent({ userPrompt, attachments }),
      },
    ];
  }

  /**
   * Prepends reasoning from the response (if any) and returns the full text response.
   * @param {Object} message - The message object from the Logits response.
   * @returns {string}
   */
  #parseReasoningFromResponse({ message }) {
    let textResponse = message?.content ?? "";
    const reasoning = extractReasoningContent(message);
    if (!!reasoning && reasoning.trim().length > 0)
      textResponse = `<think>${reasoning}</think>${textResponse}`;
    return textResponse;
  }

  async getChatCompletion(
    messages = null,
    { temperature = this.temperature } = {}
  ) {
    const result = await LLMPerformanceMonitor.measureAsyncFunction(
      this.openai.chat.completions
        .create({
          model: this.model,
          messages,
          ...temperatureParam(temperature),
        })
        .catch((e) => {
          console.error(e);
          throw new Error(e.message);
        })
    );

    if (
      !result.output.hasOwnProperty("choices") ||
      result.output.choices.length === 0
    )
      return null;

    return {
      textResponse: this.#parseReasoningFromResponse(result.output.choices[0]),
      metrics: {
        prompt_tokens: result.output.usage?.prompt_tokens || 0,
        completion_tokens: result.output.usage?.completion_tokens || 0,
        total_tokens: result.output.usage?.total_tokens || 0,
        outputTps:
          (result.output.usage?.completion_tokens || 0) / result.duration,
        duration: result.duration,
        model: this.model,
        provider: this.className,
        timestamp: new Date(),
      },
    };
  }

  async streamGetChatCompletion(
    messages = null,
    { temperature = this.temperature } = {}
  ) {
    const measuredStreamRequest = await LLMPerformanceMonitor.measureStream({
      func: this.openai.chat.completions.create({
        model: this.model,
        stream: true,
        messages,
        ...temperatureParam(temperature),
      }),
      messages,
      runPromptTokenCalculation: false,
      modelTag: this.model,
      provider: this.className,
    });
    return measuredStreamRequest;
  }

  handleStream(response, stream, responseProps) {
    return handleDefaultStreamResponseV2(response, stream, responseProps);
  }

  /**
   * Returns the capabilities of the model from the public Logits model catalog
   * (https://api.logits.com/models), which lists supported parameters and
   * input modalities for each model.
   * @returns {Promise<{tools: 'unknown' | boolean, reasoning: 'unknown' | boolean, imageGeneration: 'unknown' | boolean, vision: 'unknown' | boolean}>}
   */
  async getModelCapabilities() {
    try {
      const { data: models = [] } = await fetch(
        "https://api.logits.com/models"
      ).then((res) => {
        if (!res.ok)
          throw new Error(`Logits:getModelCapabilities - ${res.statusText}`);
        return res.json();
      });

      const model = models.find((m) => m.id === this.model);
      if (!model) throw new Error(`Logits: model ${this.model} not found`);

      const textOutput = (model.output_modalities || []).find(
        (m) => m.type === "text"
      );
      const params = textOutput?.supported_parameters || {};
      const inputs = (model.input_modalities || []).map((m) => m.type);
      return {
        tools: !!params.tools,
        reasoning: !!params.reasoning,
        imageGeneration: false,
        vision: inputs.includes("image"),
      };
    } catch (error) {
      console.error("Error getting model capabilities:", error);
      return {
        tools: "unknown",
        reasoning: "unknown",
        imageGeneration: "unknown",
        vision: "unknown",
      };
    }
  }

  // Simple wrapper for dynamic embedder & normalize interface for all LLM implementations
  async embedTextInput(textInput) {
    return await this.embedder.embedTextInput(textInput);
  }
  async embedChunks(textChunks = []) {
    return await this.embedder.embedChunks(textChunks);
  }

  async compressMessages(promptArgs = {}, rawHistory = []) {
    await this.assertModelContextLimits();
    const { messageArrayCompressor } = require("../../helpers/chat");
    const messageArray = this.constructPrompt(promptArgs);
    return await messageArrayCompressor(this, messageArray, rawHistory);
  }
}

module.exports = {
  LogitsLLM,
};
