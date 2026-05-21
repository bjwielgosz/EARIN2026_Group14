to_num(Text) :-
    to_num(Text, N),
    write(N).

to_num(Text, N) :-
    string(Text),
    normalize_input(Text, Tokens),
    parse_number(Tokens, N).

%invert input to lower case then split it into a list consists with words
normalize_input(Text, Tokens) :-
    string_lower(Text, LowerText),
    split_string(LowerText, " ", "", Tokens).
/*split_string(source text, split symbol, chars will be deleted, outputs) */

%a fact for 1000
parse_number(["one", "thousand"], 1000).

%parse numbers higher than 99
parse_number([HundredWord, "hundred" | Rest], N) :-
    unit_word(HundredWord, H),
    H > 0,
    parse_after_hundred(Rest, R),
    N is H * 100 + R.

%parse numbers lower than 99
parse_number(Tokens, N) :-
    under_100(Tokens, N).


%the first element of Rest must be "and" and then go to parse the rest of the list, if the rest of the list is empty then return 0
parse_after_hundred([], 0).
parse_after_hundred(["and" | Rest], N) :-
    under_100(Rest, N),
    N > 0.

%if the Rest list only include one element inside then check "unit""tens""teen"
under_100([Word], N) :-
    unit_word(Word, N).% go through all unit words, if can't match go next

under_100([Word], N) :-
    teen_word(Word, N).%same with unit_word

under_100([Word], N) :-
    tens_word(Word, N).

%if Rest has one more elements then go here
under_100([TensWord, UnitWord], N) :-
    tens_word(TensWord, T),
    unit_word(UnitWord, U),
    U > 0,
    N is T + U.


%facts
unit_word("zero", 0).
unit_word("one", 1).
unit_word("two", 2).
unit_word("three", 3).
unit_word("four", 4).
unit_word("five", 5).
unit_word("six", 6).
unit_word("seven", 7).
unit_word("eight", 8).
unit_word("nine", 9).

teen_word("ten", 10).
teen_word("eleven", 11).
teen_word("twelve", 12).
teen_word("thirteen", 13).
teen_word("fourteen", 14).
teen_word("fifteen", 15).
teen_word("sixteen", 16).
teen_word("seventeen", 17).
teen_word("eighteen", 18).
teen_word("nineteen", 19).

tens_word("twenty", 20).
tens_word("thirty", 30).
tens_word("forty", 40).
tens_word("fifty", 50).
tens_word("sixty", 60).
tens_word("seventy", 70).
tens_word("eighty", 80).
tens_word("ninety", 90).
