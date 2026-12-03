# Kannada NER Annotation Guidelines (Akshara — Stage 4)

These guidelines define BIO tagging (`B-PER`, `I-PER`, `B-LOC`, `I-LOC`, `B-ORG`, `I-ORG`, `O`) for Kannada text (`eval_sets/ner_gold_500.conll` and Naamapadam alignment).

## 1. Entity Types
- **`PER` (Person):** Individual human names, mythical/historical figures, and multi-token names with initials (`ಎಚ್.ಡಿ. ದೇವೇಗೌಡ` → `B-PER I-PER`, `ಡಾ. ರಾಜ್‌ಕುಮಾರ್` → `O B-PER`, excluding honorific titles `ಡಾ.`, `ಶ್ರೀ.`, `ಪ್ರೊ.`).
- **`LOC` (Location):** Cities, villages, districts, states, countries, rivers, mountains, and landmarks (`ಬೆಂಗಳೂರು`, `ಕರ್ನಾಟಕ`, `ಹಂಪಿ`, `ಕೃಷ್ಣರಾಜಸಾಗರ`).
- **`ORG` (Organization):** Government bodies, companies, universities, political parties, sports teams, and institutions (`ಇಸ್ರೋ`, `ಬಿಎಂಟಿಸಿ`, `ಇನ್ಫೋಸಿಸ್`, `ಬೆಂಗಳೂರು ವಿಶ್ವವಿದ್ಯಾಲಯ`, `ಕರ್ನಾಟಕ ಸರ್ಕಾರ`).

## 2. Kannada-Specific Rules
1. **Glued Case & Plural Suffixes:** Kannada attaches postpositions/case markers directly to the entity token (`ಬೆಂಗಳೂರಿನಲ್ಲಿ`, `ಕರ್ನಾಟಕದ`, `ಮೈಸೂರಿಗೆ`, `ಇಸ್ರೋದ`). Tag the **entire surface token** as the entity (`B-LOC`, `B-ORG`, etc.) — never split a token inside a word.
2. **No Capitalization Cue:** Kannada script has no upper/lower case; rely on context verbs (`ಹೇಳಿದರು`, `ನಡೆಯಿತು`, `ಸ್ಥಾಪಿಸಿದರು`), titles (`ಶ್ರೀ.`, `ಡಾ.`), and case endings (`-ನಲ್ಲಿ`, `-ಗೆ`, `-ಇಂದ`).
3. **Compound Place+Organization Phrases:** Organizations named after a place (`ಬೆಂಗಳೂರು ವಿಶ್ವವಿದ್ಯಾಲಯ`, `ಕರ್ನಾಟಕ ಹೈಕೋರ್ಟ್`, `ಮೈಸೂರು ಮಹಾನಗರ ಪಾಲಿಕೆ`) are tagged wholly as `B-ORG I-ORG ...`.
4. **Numbers, Dates & Demonyms:** Standalone years, currency amounts, and percentages are `O`. Adjectival demonyms when not referring to the geopolitical place (`ಭಾರತೀಯ`, `ಕನ್ನಡಿಗ`) are `O`.
5. **BIO Consistency:** Every entity span starts with `B-<TYPE>` and continues with `I-<TYPE>` for multi-token entities. An `I-<TYPE>` tag must never follow `O` or a different entity type.
