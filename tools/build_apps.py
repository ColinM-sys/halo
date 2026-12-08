"""Casual one-line requests for small terminal programs: a training pool and a wider held-out test.

Two hand-written, disjoint lists of program ideas. Neither contains the five programs of the first arena test
(multiplication quiz, dice roller, random quote picker, BMI calculator, budget planner) or its other tasks.
  data/apps_ask.jsonl    TRAIN ideas x 4 wordings: the untouched model answers these and only replies whose
                         program runs are kept (modal_eval.py answer --sets apps, then smoke, then keep_apps).
  data/arena2_val.jsonl  TEST ideas x 3 wordings: held out, never trained on.
"""
import json, random, re

TRAIN = """tip calculator|temperature converter|unit converter for length|countdown timer|stopwatch|to-do list manager|password generator|
number guessing game|hangman game|tic tac toe game|rock paper scissors game|word counter for text i paste|palindrome checker|
prime number checker|fibonacci sequence printer|simple interest calculator|loan payment calculator|currency converter with fixed rates|
grade average calculator|gpa calculator|age calculator from a birth date|leap year checker|days between two dates calculator|
caesar cipher encoder|morse code translator|binary to decimal converter|roman numeral converter|vowel counter|anagram checker|
shopping list manager|recipe scaler|calorie tracker|water intake tracker|habit tracker|expense splitter for a group|
flashcard quiz|spelling quiz|capital cities quiz|math flash cards|typing speed test|reaction time game|coin flip simulator|
magic 8 ball|random name picker|random team generator|random password checker for strength|lottery number picker|
simple calculator|scientific calculator with sin and cos|percentage calculator|discount calculator|sales tax calculator|
fuel cost calculator for a trip|mileage tracker|savings goal calculator|compound interest calculator|retirement savings estimator|
pomodoro timer|alarm that counts down minutes|world clock for a few cities|time zone converter|calendar printer for a month|
contact book|address book with search|phone number formatter|email address validator|inventory tracker|library book tracker|
student grade book|attendance tracker|seating chart randomizer|workout log|running pace calculator|one rep max calculator|
sleep log|mood journal|daily journal that saves entries|gratitude list|reading list tracker|movie watchlist|
text adventure game|maze game in the terminal|snake game in the terminal|blackjack game|war card game|memory matching game|
number sorting visualizer|bubble sort demo|binary search demo|stack and queue demo|linked list demo|
matrix adder|matrix multiplier|quadratic equation solver|triangle area calculator|circle area and circumference calculator|
pythagorean theorem calculator|gcd and lcm calculator|factorial calculator|prime factorization tool|base converter|
mean median mode calculator|standard deviation calculator|histogram printer for numbers i type|ascii bar chart maker|
ascii art banner maker|text box drawer|progress bar demo|table printer from csv text|word frequency counter|
character frequency counter|longest word finder|sentence reverser|title case converter|text wrapper to a width|
duplicate line remover|line sorter|simple find and replace tool|pig latin translator|leetspeak translator|
acronym maker|rhyme-free haiku syllable counter|word scrambler game|wordle style guessing game|crossword-free word search maker|
trivia game with a few questions|true or false quiz|vocabulary quiz|periodic table lookup|planet facts lookup|
zodiac sign finder|chinese zodiac finder|birthday reminder list|event countdown|shift schedule printer|chore rotation picker|
meal planner for a week|grocery budget tracker|pantry inventory|coffee ratio calculator|pizza slice splitter|
paint needed calculator for a room|tile calculator for a floor|wallpaper roll calculator|garden bed soil calculator|
electricity cost calculator|data usage tracker|download time estimator|file size converter|bitrate calculator|
color hex to rgb converter|rgb to hex converter|aspect ratio calculator|screen dpi calculator|pixel to cm converter|
ohms law calculator|resistor color code decoder|speed distance time calculator|density calculator|bmr calculator|
body fat estimator|heart rate zone calculator|steps to distance converter|cooking unit converter|oven temperature converter|
shoe size converter|ring size converter|invoice maker|receipt printer|simple cash register|change maker for coins|
vending machine simulator|atm simulator|bank account simulator|stock portfolio tracker with made up prices|
elevator simulator|traffic light simulator|parking lot tracker|hotel room booking tracker|movie ticket booking tool|
restaurant order taker|queue number dispenser|voting tally tool|poll taker|survey with a summary|score keeper for a game|
bowling score calculator|tennis score tracker|golf handicap calculator|chess clock|tournament bracket maker|
secret santa picker|gift budget tracker|travel packing list maker|trip itinerary planner|flight time calculator""".replace("\n", "").split("|")

TEST = """mortgage calculator|kitchen timer|note taking app|password strength checker|guess the word game|connect four game|
word and line counter|even or odd checker|collatz sequence printer|profit margin calculator|hourly wage to salary converter|
weeks until a date counter|vigenere cipher tool|hex to decimal converter|consonant counter|isogram checker|
wish list manager|macro nutrient calculator|medication reminder list|bill splitter with tip|geography quiz|
mental math trainer|higher or lower card game|fortune cookie generator|random color name picker|bingo number caller|
fraction calculator|markup calculator|car loan calculator|carbon footprint estimator|study timer|
meeting time finder across time zones|year calendar printer|recipe book with search|iban-free account number checker|
warehouse stock counter|class roster manager|gym routine planner|swim pace calculator|dream journal|podcast queue tracker|
treasure hunt text game|minesweeper in the terminal|battleship game|solitaire-free go fish card game|insertion sort demo|
queue simulator|vector calculator|cubic volume calculator|rectangle perimeter calculator|percentile calculator|
box plot summary printer|ascii line chart maker|ascii calendar art|sentence counter|longest line finder|
camel case to snake case converter|text centering tool|blank line remover|simple spell checker with a word list|
emoji-free text shortener|initials maker|number to words converter|word ladder game|capital letters quiz|
element symbol quiz|moon phase lookup|anniversary reminder list|weekly timetable printer|cleaning schedule maker|
lunch picker|fridge inventory|tea steeping timer|cake pan converter|fence length calculator|concrete volume calculator|
water bill estimator|backup size estimator|image resolution calculator|hsl to rgb converter|font size converter|
voltage divider calculator|capacitor code decoder|acceleration calculator|kinetic energy calculator|ideal weight estimator|
hydration calculator|stride length calculator|baking substitution lookup|clothing size converter|quote and estimate maker|
tip jar tracker|coin counter|toll booth simulator|library checkout simulator|crypto-free piggy bank tracker|
bus timetable lookup|taxi fare calculator|car rental cost calculator|pet feeding schedule|plant watering tracker|
raffle ticket drawer|karaoke queue manager|trivia score board|darts score calculator|basketball stat tracker|
round robin schedule maker|potluck sign up list|party budget planner-free guest list manager|camping checklist maker|
road trip fuel stop planner""".replace("\n", "").split("|")

TRAIN_WORD = ["can u make a {a}", "make me a {a}", "write me a {a} in python", "could you make a {a} pls", "i need a {a}", "build a {a}",
              "make a {a} that runs in the terminal", "yo can you whip up a {a}", "i want a simple {a}", "make a quick {a}", "{a} please, python",
              "hey can you code a {a} for me", "need a little {a} script", "can you write a {a}"]
TEST_WORD = ["can you put together a {a}", "pls make a {a}", "code me a {a}", "i'd like a {a} i can run in the terminal", "a {a}, in python",
             "throw together a quick {a}", "would you build me a {a}", "looking for a small {a} program", "create a {a}"]
OLD = ["multiplication quiz", "dice roller", "quote picker", "bmi calculator", "budget planner", "pong"]


def clean(names):
    out = []
    for n in names:
        n = re.sub(r"\b[a-z]+-free ", "", n.strip())
        if n and n not in out:
            out.append(n)
    return out


def main():
    r = random.Random(41)
    tr, te = clean(TRAIN), clean(TEST)
    assert not set(tr) & set(te), set(tr) & set(te)
    for n in tr + te:
        assert not any(o in n for o in OLD), n
    old_q = {json.loads(l)["messages"][0]["content"].strip().lower() for l in open("data/arena_val.jsonl", encoding="utf-8")}

    def write(path, names, words, k):
        rows = []
        for n in names:
            for w in r.sample(words, k):
                q = w.format(a=n)
                q = re.sub(r"\ba ([aeiou])", r"an \1", q)
                assert q.lower() not in old_q
                rows.append({"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": ""}], "app": n})
        r.shuffle(rows)
        with open(path, "w", encoding="utf-8") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(path, "ideas", len(names), "rows", len(rows), "| e.g.", rows[0]["messages"][0]["content"])

    write("data/apps_ask.jsonl", tr, TRAIN_WORD, 4)
    write("data/arena2_val.jsonl", te, TEST_WORD, 3)


main()
