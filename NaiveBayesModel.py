class NaiveBayesModel:

    def __init__(self):
        self.class_word_counts = {} # сколько раз слово встречалось в документах класса c Wic
        self.class_total_words = {} # кол-во слов в документах класса с Lc
        self.class_doc_counts = {} # кол-во документов принадлежащих классу с Dc
        self.vocabulary = set() # все уникальные слова \V\    (set - хранит уникальные значения)
        self.total_documents = 0 # количество документов D

        self._init_class_(class_name=0)
        self._init_class_(class_name=1)


    def _init_class_(self, class_name):
        if class_name not in self.class_doc_counts:
            self.class_word_counts[class_name] = {}
            self.class_total_words[class_name] = 0
            self.class_doc_counts[class_name] = 0


    def class_probability(self, class_name):
        return self.class_doc_counts[class_name]/self.total_documents


    def word_probability(self,  word, class_name):
        # можно добавить проверку на наличие передаваемого класса

        wic = self.class_word_counts[class_name].get(word, 0)
#         посчитай сколько вхождений "слова" в массив этого класса, если ни одного - верни 0
        Lc = self.class_total_words[class_name]
        V = len(self.vocabulary)

        return (wic + 1)/(V + Lc)


    def top_spam_words(self, class_name,  top_num):
        words_count_spam = sorted(self.class_word_counts[class_name].items(), key=lambda x: x[1], reverse=True)[:top_num]
        for word, count in words_count_spam:
            print(f'Слово "{word}" встречается {count} раз в {"спам" if class_name==1 else "не-спам"}-письмах')


    def view_vocabulary(self, count):
        list_vocab = list(self.vocabulary)
        for i, word in enumerate(list_vocab[:count]):
            if i%6 == 0 and i != 0: print()
            print(f'"{word}"', end='\n' if i == (count-1) else ', ')


    def __str__(self):
        return f"Модель: {len(self.vocabulary)} слов, {len(self.class_doc_counts)} класса"


    def info(self):
        print('\n____________________________Model____________________________')
        print(f"Всего документов: {self.total_documents}")
        print(f"Классы: {list(self.class_doc_counts.keys())}")
        print(f"Спам документов: {self.class_doc_counts[1]}")
        print(f"Не спам документов: {self.class_doc_counts[0]}")
        print(f"Словарь: {len(self.vocabulary)} слов")