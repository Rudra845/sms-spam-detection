import math
import re


class SimpleSpamModel:
    def fit(self, messages, labels):
        self.classes_ = [0, 1]
        self.document_counts = {0: 0, 1: 0}
        self.word_counts = {0: {}, 1: {}}
        vocabulary = set()

        for message, label in zip(messages, labels):
            label = int(label)
            self.document_counts[label] += 1
            for word in self.tokenize(message):
                self.word_counts[label][word] = self.word_counts[label].get(word, 0) + 1
                vocabulary.add(word)

        self.vocabulary_size = len(vocabulary)
        self.total_documents = sum(self.document_counts.values())
        return self

    @staticmethod
    def tokenize(message):
        return re.findall(r"[a-z0-9]+", message.lower())

    def predict(self, messages):
        probabilities = self.predict_proba(messages)
        return [1 if row[1] >= 0.5 else 0 for row in probabilities]

    def predict_proba(self, messages):
        results = []
        for message in messages:
            scores = []
            for label in self.classes_:
                score = math.log(self.document_counts[label] / self.total_documents)
                word_total = sum(self.word_counts[label].values())
                denominator = word_total + self.vocabulary_size
                for word in self.tokenize(message):
                    count = self.word_counts[label].get(word, 0)
                    score += math.log((count + 1) / denominator)
                scores.append(score)

            maximum = max(scores)
            exponentials = [math.exp(score - maximum) for score in scores]
            total = sum(exponentials)
            results.append([value / total for value in exponentials])
        return results
