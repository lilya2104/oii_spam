from kursach_oii.DataPreparation import prepare_text
from kursach_oii.NaiveBayesModel import NaiveBayesModel

class NaiveBayesLearner:

    def __init__(self):
        self.model = NaiveBayesModel()


    def add_example(self,  text, class_name): # обновляем данные для каждой строчки
        words = prepare_text(text)

        self.model.total_documents += 1 # увеличилось кол-во документов вообще D
        self.model.class_doc_counts[class_name] += 1 # увеличилось кол-во документов класса Dc
        self.model.class_total_words[class_name] += len(words) # увеличилось кол-во слов в классе Lc

        for word in words:
            self.model.class_word_counts[class_name][word] = (
                    self.model.class_word_counts[class_name].get(word, 0) + 1)
            self.model.vocabulary.add(word)


    def train(self, examples): # прогоняем каждую строчку, чтоб обновить данные
        print('Модель обучается...')
        for text, class_name in examples:
            self.add_example(text, class_name)
        print('Модель обучена!!')
        return self.model
