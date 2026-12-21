# Thresholds are starting guesses
DIGIT_RATIO_LIMIT = 0.3  # drop chunks that are more than 30% digits (tables)
OVERLAP_LIMIT = 0.6  # drop pairs that share more than 60% of their words
MIN_CHUNK_LENGTH = 200  # drop very short chunks


def digit_ratio(text):
    digit_count = 0
    for character in text:
        if character.isdigit():
            digit_count = digit_count + 1
    return digit_count / max(len(text), 1)


def starts_mid_sentence(text):
    # Find the first letter. If it is lowercase, the chunk starts mid-sentence.
    for character in text:
        if character.isalpha():
            return character.islower()
    return True  # no letters at all, so treat it as bad


def is_good_chunk(text):
    if len(text) < MIN_CHUNK_LENGTH:
        return False
    if digit_ratio(text) > DIGIT_RATIO_LIMIT:
        return False
    if starts_mid_sentence(text):
        return False
    return True


def word_overlap(text_a, text_b):
    words_a = set(text_a.lower().split())
    words_b = set(text_b.lower().split())

    shared_count = 0
    for word in words_a:
        if word in words_b:
            shared_count = shared_count + 1

    smaller_size = min(len(words_a), len(words_b))
    return shared_count / max(smaller_size, 1)


def is_different_enough(text_a, text_b):
    return word_overlap(text_a, text_b) <= OVERLAP_LIMIT
