#pragma once

#include <vector>
#include <string>
#include <sstream>
#include <stdexcept>
#include <iostream>
#include <cstdlib>
#include <pqxx/pqxx>
#include <curl/curl.h>
#include "http_utils.h"


struct ChunkRef {
    std::string source;
    std::string section;
    std::string text;
};

inline std::string format_numbered_context(const std::vector<ChunkRef> &chunks) {
    std::ostringstream ctx;
    for (size_t i = 0; i < chunks.size(); ++i) {
        ctx << "[" << (i + 1) << "] (source: " << chunks[i].source
            << ", section: " << chunks[i].section << ")\n"
            << chunks[i].text << "\n\n";
    }
    return ctx.str();
}

inline std::string build_prompt(const std::string &query, const std::vector<ChunkRef> &chunks) {
    std::string ctx = format_numbered_context(chunks);


    std::ostringstream prompt;
    prompt << "You are a technical assistant answering questions using ONLY the numbered "
           << "context passages below. Do not use outside knowledge.\n"
           << "When you use information from a passage, cite it inline using its number, "
           << "like [1] or [2].\n"
           << "If the context does not contain enough information to answer the question, "
           << "say so explicitly instead of guessing.\n\n"
           << "Context:\n" << ctx
           << "Question: " << query << "\n\n"
           << "Answer:";

    return prompt.str();
}

inline std::string call_gemini(CURL *curl, const std::string &prompt) {
    const char *api_key = std::getenv("GEMINI_API_KEY");
    if (!api_key) {
        throw std::runtime_error("GEMINI_API_KEY environment variable not set");
    }

    json request_body = {
        {"contents", json::array({
            json{{"parts", json::array({ json{{"text", prompt}} })}}
        })}
    };
    std::string request_str = request_body.dump();

    std::string response_str;
    std::string url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-lite:generateContent";

    curl_easy_setopt(curl, CURLOPT_URL, url.c_str());
    curl_easy_setopt(curl, CURLOPT_POSTFIELDS, request_str.c_str());
    curl_easy_setopt(curl, CURLOPT_WRITEFUNCTION, write_callback);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, &response_str);

    struct curl_slist *headers = nullptr;
    headers = curl_slist_append(headers, "Content-Type: application/json");
    std::string auth_header = std::string("x-goog-api-key: ") + api_key;
    headers = curl_slist_append(headers, auth_header.c_str());
    curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);

    CURLcode res = curl_easy_perform(curl);
    curl_slist_free_all(headers);

    if (res != CURLE_OK) {
        throw std::runtime_error(std::string("curl error: ") + curl_easy_strerror(res));
    }

    json response_json;
    try {
        response_json = json::parse(response_str);
    } catch (const std::exception &e) {
        std::cerr << "Failed to parse Gemini response. Raw response was:\n" << response_str << std::endl;
        throw;
    }

    if (!response_json.contains("candidates") || response_json["candidates"].empty()) {
        std::cerr << "Unexpected Gemini response. Raw response was:\n" << response_str << std::endl;
        throw std::runtime_error("Gemini did not return a candidate response");
    }

    return response_json["candidates"][0]["content"]["parts"][0]["text"].get<std::string>();
}