from kursach_oii.DataPreparation import prepare_text


class NaiveBayesClassifier:

    def __init__(self, model):
        self.model = model


    def check_with_testdf(self, test):
        print('\nПроверяем точность модели на тестовых данных...')
        true, all = 0, 0

        for text, class_name in test:
            predict_class = self.classify(text)
            all += 1
            if predict_class == class_name:
                true += 1

        accuracy = true/all
        print(f'Итог: {true}/{all} правильных, точность: {accuracy:.3%}')
        return accuracy


    def classify(self, text):
        resault_class = None
        resault_score = -111111
        words = prepare_text(text)

        for class_name in self.model.class_doc_counts.keys():
            score = self.calculate_score(words, class_name)

            if score > resault_score:
                resault_score = score
                resault_class = class_name

        return resault_class


    def calculate_score(self, words, class_name):
        import math

        score = math.log(self.model.class_probability(class_name))

        for word in words:
            score += math.log(self.model.word_probability(word, class_name))

        return score

