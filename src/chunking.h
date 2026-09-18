#pragma once

#include <string>
#include <vector>
#include <sstream>
#include <regex>
#include <cctype>
#include <array>
#include <memory>
#include <stdexcept>

struct Chunk {
    std::string source;
    std::string section;
    int position;
    std::string text;
};

#ifdef _WIN32
    #define POPEN _popen
    #define PCLOSE _pclose
#else
    #define POPEN popen
    #define PCLOSE pclose
#endif

inline std::string run_command(const std::string &cmd) {
    std::array<char, 4096> buffer;
    std::string result;
    std::unique_ptr<FILE, decltype(&PCLOSE)> pipe(POPEN(cmd.c_str(), "r"), PCLOSE);
    if (!pipe) {
        throw std::runtime_error("popen() failed");
    }
    while (fgets(buffer.data(), buffer.size(), pipe.get()) != nullptr) {
        result += buffer.data();
    }
    return result;
}
inline int leading_section_number(const std::string &s) {
    size_t i = 0;
    while (i < s.size() && std::isspace((unsigned char)s[i])) i++;
    size_t start = i;
    while (i < s.size() && std::isdigit((unsigned char)s[i])) i++;
    if (i == start) return -1;
    try {
        return std::stoi(s.substr(start, i - start));
    } catch (...) {
        return -1;
    }
}

inline std::string strip_trailing_punct(const std::string &w) {
    std::string r = w;
    while (!r.empty() && !std::isalnum((unsigned char)r.back())) r.pop_back();
    return r;
}

inline std::string to_lower(const std::string &s) {
    std::string r = s;
    for (auto &c : r) c = (char)std::tolower((unsigned char)c);
    return r;
}

inline bool looks_like_body_sentence(const std::string &title_part) {
    static const std::vector<std::string> sentence_openers = {
        "is", "are", "was", "were", "it", "its", "when", "if", "then",
        "who", "which", "must", "will", "can", "once", "after", "before"
    };
    std::stringstream ss(title_part);
    std::string first;
    if (!(ss >> first)) return false;
    first = to_lower(strip_trailing_punct(first));
    for (const auto &w : sentence_openers) {
        if (first == w) return true;
    }
    return false;
}

inline bool is_heading_line(const std::string &line) {
    static const std::regex heading_re(R"(^\s*(\d+(\.\d+)*)\.?\s+([A-Z][A-Za-z ,\-]{1,60})\s*$)");
    std::smatch m;
    if (!std::regex_match(line, m, heading_re)) return false;
    int n = leading_section_number(line);
    if (n < 1 || n > 20) return false;
    std::string title_part = m[3].str();
    if (looks_like_body_sentence(title_part)) return false;
    return true;
}

inline bool is_bare_section_number(const std::string &line) {
    static const std::regex bare_re(R"(^\s*\d+(\.\d+)*\.?\s*$)");
    if (!std::regex_match(line, bare_re)) return false;
    int n = leading_section_number(line);
    return n >= 1 && n <= 20;
}

inline bool looks_like_title(const std::string &line) {
    if (line.empty() || line.size() > 60) return false;
    return std::isupper((unsigned char)line[0]);
}

inline std::vector<std::string> split_lines(const std::string &text) {
    std::vector<std::string> lines;
    std::stringstream ss(text);
    std::string line;
    while (std::getline(ss, line)) {
        lines.push_back(line);
    }
    return lines;
}

inline std::vector<std::string> split_words(const std::string &text) {
    std::vector<std::string> words;
    std::stringstream ss(text);
    std::string w;
    while (ss >> w) {
        words.push_back(w);
    }
    return words;
}

inline std::vector<Chunk> chunk_text(const std::string &raw_text, const std::string &source,
                                      int target_words = 130, int overlap_words = 20) {
    std::vector<Chunk> chunks;
    std::vector<std::string> lines = split_lines(raw_text);

    for (auto &l : lines) {
        while (!l.empty() && (l.back() == '\r' || l.back() == ' ')) l.pop_back();
    }

    std::string current_section = "preamble";
    std::vector<std::string> word_buffer;
    int position = 0;

    auto flush_chunk = [&](bool carry_overlap) {
        if (word_buffer.empty()) return;
        std::string chunk_text_str;
        for (size_t i = 0; i < word_buffer.size(); ++i) {
            if (i > 0) chunk_text_str += " ";
            chunk_text_str += word_buffer[i];
        }
        chunks.push_back({source, current_section, position, chunk_text_str});
        position++;

        if (carry_overlap && (int)word_buffer.size() > overlap_words) {
            std::vector<std::string> tail(word_buffer.end() - overlap_words, word_buffer.end());
            word_buffer = tail;
        } else {
            word_buffer.clear();
        }
    };

    size_t i = 0;
    while (i < lines.size()) {
        const std::string &line = lines[i];

        if (line.empty()) { i++; continue; }

        if (is_heading_line(line)) {
            flush_chunk(false);
            current_section = line;
            i++;
            continue;
        }

        if (is_bare_section_number(line)) {
            size_t j = i + 1;
            while (j < lines.size() && lines[j].empty()) j++;
            if (j < lines.size() && looks_like_title(lines[j]) && !looks_like_body_sentence(lines[j])) {
                flush_chunk(false);
                current_section = line + " " + lines[j];
                i = j + 1;
                continue;
            }
        }

        auto words = split_words(line);
        word_buffer.insert(word_buffer.end(), words.begin(), words.end());

        if ((int)word_buffer.size() >= target_words) {
            flush_chunk(true);
        }

        i++;
    }
    flush_chunk(false);

    return chunks;
}
