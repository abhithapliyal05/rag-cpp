#include <iostream>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>
#include <algorithm>
#include <cctype>
#include <pqxx/pqxx>
#include <curl/curl.h>
#include "http_utils.h"
#include "llm_utils.h"
#include <thread>
#include <chrono>

std::string to_lower_str(const std::string &s) {
    std::string r = s;
    for (auto &c : r) c = (char)std::tolower((unsigned char)c);

    // Normalize PDF ligature glyphs that pdftotext passes through literally
    // (see Day 3 notes) so keyword matching isn't fooled by e.g. "deﬁned" vs "defined".
    auto replace_all = [](std::string &str, const std::string &from, const std::string &to) {
        size_t pos = 0;
        while ((pos = str.find(from, pos)) != std::string::npos) {
            str.replace(pos, from.size(), to);
            pos += to.size();
        }
    };
    replace_all(r, "\xEF\xAC\x81", "fi"); // ﬁ
    replace_all(r, "\xEF\xAC\x82", "fl"); // ﬂ

    return r;
}

bool contains_ci(const std::string &haystack, const std::string &needle) {
    return to_lower_str(haystack).find(to_lower_str(needle)) != std::string::npos;
}

// Asks Gemini to judge whether an answer's claims are actually supported by the
// retrieved context, on a 1-5 scale. Returns the score plus a short justification.
struct FaithfulnessScore {
    int score;
    std::string reasoning;
};

FaithfulnessScore judge_faithfulness(CURL *curl, const std::string &query,
                                      const std::string &context, const std::string &answer) {
    std::ostringstream judge_prompt;
    judge_prompt << "You are evaluating an AI-generated answer for faithfulness to its source context.\n"
                 << "Faithfulness means: every factual claim in the answer is actually supported by "
                 << "the context. An answer that adds unsupported claims, or contradicts the context, "
                 << "is unfaithful even if it sounds correct.\n\n"
                 << "Context:\n" << context << "\n\n"
                 << "Question: " << query << "\n\n"
                 << "Answer to evaluate: " << answer << "\n\n"
                 << "Score the answer's faithfulness from 1 to 5:\n"
                 << "5 = every claim is directly supported by the context\n"
                 << "3 = mostly supported, but includes a minor unsupported detail\n"
                 << "1 = makes claims not supported by, or contradicting, the context\n\n"
                 << "Respond with ONLY a JSON object, no other text, in exactly this form:\n"
                 << "{\"score\": <integer 1-5>, \"reasoning\": \"<one sentence>\"}";

    std::string judge_response = call_gemini(curl, judge_prompt.str());

    // Gemini sometimes wraps JSON in markdown code fences despite instructions -- strip if present.
    size_t start = judge_response.find('{');
    size_t end = judge_response.rfind('}');
    if (start == std::string::npos || end == std::string::npos || end < start) {
        throw std::runtime_error("Judge did not return parseable JSON: " + judge_response);
    }
    std::string json_part = judge_response.substr(start, end - start + 1);

    json parsed = json::parse(json_part);
    FaithfulnessScore result;
    result.score = parsed["score"].get<int>();
    result.reasoning = parsed["reasoning"].get<std::string>();
    return result;
}

struct EvalQuestion {
    int id;
    std::string query;
    std::vector<std::string> expected_sources;
    std::vector<std::string> expected_keywords;
};

int main() {
    std::ifstream f("eval/dataset.json");
    if (!f) {
        std::cerr << "Could not open eval/dataset.json -- run this from the project root." << std::endl;
        return 1;
    }
    json dataset;
    f >> dataset;

    std::vector<EvalQuestion> questions;
    for (const auto &item : dataset) {
        EvalQuestion q;
        q.id = item["id"].get<int>();
        q.query = item["query"].get<std::string>();
        q.expected_sources = item["expected_sources"].get<std::vector<std::string>>();
        q.expected_keywords = item["expected_keywords"].get<std::vector<std::string>>();
        questions.push_back(q);
    }

    curl_global_init(CURL_GLOBAL_DEFAULT);
    CURL *curl = curl_easy_init();
    if (!curl) {
        std::cerr << "Failed to init curl" << std::endl;
        return 1;
    }

    pqxx::connection conn(
        "host=localhost port=5432 dbname=ragdb user=postgres password=devpassword"
    );

    std::ofstream out("eval/results.txt", std::ios::binary);

    int recall_hits = 0, recall_total = 0;
    int faith_total = 0, faith_sum = 0;
    double mrr_sum = 0.0, hybrid_mrr_sum =0.0, dense_mrr_sum = 0.0;
    const int k = 3;

    for (const auto &q : questions) {
        std::vector<float> embedding = get_query_embedding(curl, q.query);
        std::string embedding_literal = embedding_to_pgvector_literal(embedding);

                        pqxx::work txn(conn);
        auto dense_result = dense_only_search(txn, embedding_literal, 20);
        auto candidates = hybrid_search(txn, embedding_literal, q.query, 20);
        txn.commit();

        double dense_reciprocal_rank = 0.0;
        {
            int rank = 0;
            for (const auto &row : dense_result) {
                std::string source = row["source"].c_str();
                std::string text = row["text"].c_str();
                std::string section = row["section"].c_str();
                bool source_ok = std::find(q.expected_sources.begin(), q.expected_sources.end(), source)
                                  != q.expected_sources.end();
                bool keyword_ok = q.expected_keywords.empty();
                for (const auto &kw : q.expected_keywords) {
                    if (contains_ci(text, kw) || contains_ci(section, kw)) { keyword_ok = true; break; }
                }
                if (source_ok && keyword_ok) { dense_reciprocal_rank = 1.0 / (double)(rank + 1); break; }
                rank++;
            }
        }

        std::vector<ChunkRef> candidate_chunks;
        std::vector<std::string> candidate_texts;
        for (const auto &row : candidates) {
            candidate_chunks.push_back({row["source"].c_str(), row["section"].c_str(), row["text"].c_str()});
            candidate_texts.push_back(row["text"].c_str());
        }

                // Baseline: MRR on hybrid search's raw order, before reranking touches it.
        double hybrid_reciprocal_rank = 0.0;
        for (size_t rank = 0; rank < candidate_chunks.size(); ++rank) {
            const ChunkRef &c = candidate_chunks[rank];
            bool source_ok = std::find(q.expected_sources.begin(), q.expected_sources.end(), c.source)
                              != q.expected_sources.end();
            bool keyword_ok = q.expected_keywords.empty();
            for (const auto &kw : q.expected_keywords) {
                if (contains_ci(c.text, kw) || contains_ci(c.section, kw)) { keyword_ok = true; break; }
            }
            if (source_ok && keyword_ok) { hybrid_reciprocal_rank = 1.0 / (double)(rank + 1); break; }
        }

        auto reranked = rerank_candidates(curl, q.query, candidate_texts);

        std::vector<ChunkRef> top_chunks;
        for (size_t i = 0; i < reranked.size() && i < (size_t)k; ++i) {
            top_chunks.push_back(candidate_chunks[reranked[i].original_index]);
        }

        bool is_out_of_scope_question = q.expected_sources.empty();
        bool found_match = false;
        double reciprocal_rank = 0.0; // 0 if never found within the reranked list

        for (size_t rank = 0; rank < reranked.size(); ++rank) {
            const ChunkRef &c = candidate_chunks[reranked[rank].original_index];
            bool source_ok = std::find(q.expected_sources.begin(), q.expected_sources.end(), c.source)
                              != q.expected_sources.end();
            bool keyword_ok = q.expected_keywords.empty();
            for (const auto &kw : q.expected_keywords) {
                if (contains_ci(c.text, kw) || contains_ci(c.section, kw)) { keyword_ok = true; break; }
            }
            if (source_ok && keyword_ok) {
                if (reciprocal_rank == 0.0) reciprocal_rank = 1.0 / (double)(rank + 1);
                if ((int)rank < k) found_match = true;
            }
        }

        out << "--- q" << q.id << ": \"" << q.query << "\" ---\n";

        if (is_out_of_scope_question) {
            out << "[SKIP-OOS] out-of-scope, review manually\n\n";
            continue;
        }

                        recall_total++;
        if (found_match) recall_hits++;
        mrr_sum += reciprocal_rank;
        hybrid_mrr_sum += hybrid_reciprocal_rank;
        dense_mrr_sum += dense_reciprocal_rank;
        out << "[recall: " << (found_match ? "PASS" : "FAIL") << "] [dense RR: " << dense_reciprocal_rank
            << " -> hybrid RR: " << hybrid_reciprocal_rank << " -> reranked RR: " << reciprocal_rank << "]\n";

        // Faithfulness: generate a real answer, then judge it against the retrieved context.
                // Faithfulness: generate a real answer, then judge it against the retrieved context.
        try {
            std::string prompt = build_prompt(q.query, top_chunks);
            std::this_thread::sleep_for(std::chrono::seconds(4)); // stay under free-tier RPM

            std::string answer = call_gemini(curl, prompt);
            std::this_thread::sleep_for(std::chrono::seconds(4));

            std::string context = format_numbered_context(top_chunks);
            FaithfulnessScore fs = judge_faithfulness(curl, q.query, context, answer);
            faith_total++;
            faith_sum += fs.score;

            out << "[faithfulness: " << fs.score << "/5] " << fs.reasoning << "\n";
            out << "  answer: " << answer.substr(0, 200) << (answer.size() > 200 ? "..." : "") << "\n\n";

        } catch (const std::exception &e) {
            out << "[faithfulness: ERROR] " << e.what() << "\n\n";
            std::cerr << "  [warning] faithfulness scoring failed for q" << q.id << ": " << e.what() << std::endl;
        }

        std::cout << "  processed q" << q.id << " (" << recall_total << "/" << (questions.size() - 2) << ")\n";
    }

        double recall = recall_total > 0 ? (double)recall_hits / recall_total : 0.0;
    double avg_faith = faith_total > 0 ? (double)faith_sum / faith_total : 0.0;
        double mrr = recall_total > 0 ? mrr_sum / recall_total : 0.0;
    double hybrid_mrr = recall_total > 0 ? hybrid_mrr_sum / recall_total : 0.0;
    double dense_mrr = recall_total > 0 ? dense_mrr_sum / recall_total : 0.0;

    out << "\n=== Recall@" << k << ": " << recall_hits << "/" << recall_total
        << " (" << (recall * 100.0) << "%) ===\n";
    out << "=== MRR (dense only): " << dense_mrr << " ===\n";
    out << "=== MRR (hybrid search): " << hybrid_mrr << " ===\n";
    out << "=== MRR (after reranking): " << mrr << " ===\n";
    out << "=== Avg Faithfulness: " << avg_faith << "/5 (" << faith_total << " scored) ===\n";
    out.close();

    std::cout << "\nDone.\n";
    std::cout << "Recall@" << k << ": " << recall_hits << "/" << recall_total << " (" << (recall * 100.0) << "%)\n";
    std::cout << "MRR: " << mrr << "\n";
    std::cout << "Avg Faithfulness: " << avg_faith << "/5\n";

    std::cout << "\nDone.\n";
    std::cout << "Recall@" << k << ": " << recall_hits << "/" << recall_total << " (" << (recall * 100.0) << "%)\n";
    std::cout << "Avg Faithfulness: " << avg_faith << "/5\n";
    std::cout << "Full results in eval/results.txt\n";

    curl_easy_cleanup(curl);
    curl_global_cleanup();
    return 0;
}