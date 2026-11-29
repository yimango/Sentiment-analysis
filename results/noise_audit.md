# Sentiment140 Validation Label-Noise Audit

Sentiment140 labels are generated via **distant supervision** (presence of positive/negative emoticons),
which introduces systematic label noise (sarcasm, irony, quoted text, and mixed-sentiment tweets).
This audit flags validation examples where the calibrated Track 4 ensemble strongly disagrees with the
recorded Sentiment140 label (`abs(p_ens - y) > 0.90`).

## Summary Statistics

| Metric | Value |
| --- | ---: |
| Validation examples audited | 126,470 |
| High-confidence disagreements (`abs(p_ens - y) > 0.90`) | 2,878 (2.28%) |
| Labeled Negative (`0`), predicted Strongly Positive (`p > 0.90`) | 1,370 (1.08%) |
| Labeled Positive (`1`), predicted Strongly Negative (`p < 0.10`) | 1,508 (1.19%) |
| Unanimous component disagreement with recorded label (among `>0.90`) | 2,491 (86.6% of flagged) |
| Disagreements at `> 0.80` | 5,818 (4.60%) |
| Disagreements at `> 0.95` | 1,170 (0.93%) |

## Top 20 Highest-Confidence Label Disagreements

| Rank | Val Idx | Recorded Label | Ensemble Pred | `p_ens(Pos)` | `abs(p_ens - y)` | Component `p(Pos)` | Tweet Text |
| ---: | ---: | --- | --- | ---: | ---: | --- | --- |
| 1 | 49456 | Negative (0) | Positive | 0.9873 | 0.9873 | track1_tfidf=0.998, track2a_textcnn=0.995, track2b_attnbilstm=0.975, track3a_twitter_roberta=0.978 | @abbiiix  hehe thaaaanks abbii! ;) ooh! btw your hair is sooooo cool! i love it! |
| 2 | 96364 | Negative (0) | Positive | 0.9869 | 0.9869 | track1_tfidf=0.994, track2a_textcnn=0.990, track2b_attnbilstm=0.981, track3a_twitter_roberta=0.980 | @milagro88 Hi Mila! Yeah, TGIF! My kids are coming today, so I'm looking forward to the weekend |
| 3 | 35222 | Positive (1) | Negative | 0.0134 | 0.9866 | track1_tfidf=0.001, track2a_textcnn=0.011, track2b_attnbilstm=0.030, track3a_twitter_roberta=0.023 | now i'm sick |
| 4 | 100691 | Positive (1) | Negative | 0.0140 | 0.9860 | track1_tfidf=0.001, track2a_textcnn=0.014, track2b_attnbilstm=0.035, track3a_twitter_roberta=0.024 | @_shaleeta i'm sorry. that is not a good feeling. i wish i could somehow help |
| 5 | 46688 | Negative (0) | Positive | 0.9860 | 0.9860 | track1_tfidf=0.992, track2a_textcnn=0.992, track2b_attnbilstm=0.975, track3a_twitter_roberta=0.979 | @robiscate hello, how are you? like your shoes, love your hair |
| 6 | 107447 | Positive (1) | Negative | 0.0141 | 0.9859 | track1_tfidf=0.003, track2a_textcnn=0.020, track2b_attnbilstm=0.021, track3a_twitter_roberta=0.023 | am worried about my poorly looking puppy |
| 7 | 111136 | Positive (1) | Negative | 0.0151 | 0.9849 | track1_tfidf=0.005, track2a_textcnn=0.038, track2b_attnbilstm=0.013, track3a_twitter_roberta=0.023 | @BeverlySchmitt My poor mom is in the ER this morning, my bro graduates today &amp; still packing his dorm &amp; I'm ill |
| 8 | 33233 | Positive (1) | Negative | 0.0155 | 0.9845 | track1_tfidf=0.000, track2a_textcnn=0.047, track2b_attnbilstm=0.040, track3a_twitter_roberta=0.026 | @johnfeeii Sad for you |
| 9 | 69716 | Positive (1) | Negative | 0.0156 | 0.9844 | track1_tfidf=0.001, track2a_textcnn=0.027, track2b_attnbilstm=0.045, track3a_twitter_roberta=0.027 | i been so sad cos I got paid, paid a few bills &amp; had no money left. Couldnt figure out why. A company returned $500 to me. Accident debit |
| 10 | 15801 | Positive (1) | Negative | 0.0159 | 0.9841 | track1_tfidf=0.003, track2a_textcnn=0.011, track2b_attnbilstm=0.030, track3a_twitter_roberta=0.026 | Never got 2 beach bloody weather cloudy n cold i so need 2 move somewhere hot |
| 11 | 61114 | Negative (0) | Positive | 0.9841 | 0.9841 | track1_tfidf=0.992, track2a_textcnn=0.986, track2b_attnbilstm=0.966, track3a_twitter_roberta=0.977 | @PreppyDude LOL....that made me laugh out loud hee hee |
| 12 | 10242 | Positive (1) | Negative | 0.0161 | 0.9839 | track1_tfidf=0.004, track2a_textcnn=0.012, track2b_attnbilstm=0.032, track3a_twitter_roberta=0.025 | At work and it sucks i wana be at home and have another saturday night! |
| 13 | 112711 | Positive (1) | Negative | 0.0161 | 0.9839 | track1_tfidf=0.002, track2a_textcnn=0.031, track2b_attnbilstm=0.047, track3a_twitter_roberta=0.024 | @suzosusan He can't leave us, it's so hard to say goodbye |
| 14 | 120495 | Positive (1) | Negative | 0.0162 | 0.9838 | track1_tfidf=0.004, track2a_textcnn=0.012, track2b_attnbilstm=0.038, track3a_twitter_roberta=0.025 | Back to work. I miss the weekend already. |
| 15 | 106901 | Positive (1) | Negative | 0.0163 | 0.9837 | track1_tfidf=0.002, track2a_textcnn=0.025, track2b_attnbilstm=0.025, track3a_twitter_roberta=0.026 | @saxa246 really? i'm sitting under air condition and still no help .... i hate this weather |
| 16 | 26882 | Negative (0) | Positive | 0.9837 | 0.9837 | track1_tfidf=0.978, track2a_textcnn=0.989, track2b_attnbilstm=0.974, track3a_twitter_roberta=0.978 | New interview about Wolfram\|Alpha http://tr.im/in2l  Insanely cool. Can't wait for the launch in May  #wolframalpha #search #semantic-web |
| 17 | 68778 | Negative (0) | Positive | 0.9835 | 0.9835 | track1_tfidf=0.987, track2a_textcnn=0.991, track2b_attnbilstm=0.977, track3a_twitter_roberta=0.976 | @LiLChickie REALLY?  Thank you SO MUCH! I just use my voice to get my songs heard  So REALLY wonderful to have a compliment like that! xx |
| 18 | 52069 | Positive (1) | Negative | 0.0166 | 0.9834 | track1_tfidf=0.008, track2a_textcnn=0.028, track2b_attnbilstm=0.025, track3a_twitter_roberta=0.024 | is missin' my Ma R.I.P  one sweet day... |
| 19 | 31036 | Negative (0) | Positive | 0.9834 | 0.9834 | track1_tfidf=0.993, track2a_textcnn=0.942, track2b_attnbilstm=0.958, track3a_twitter_roberta=0.978 | @christinajade Farrah was a beauty  @antipov Hello! Nice to 'meet' ya!  @Winkfromblueyes you're too kind. TY! |
| 20 | 12336 | Positive (1) | Negative | 0.0167 | 0.9833 | track1_tfidf=0.012, track2a_textcnn=0.018, track2b_attnbilstm=0.023, track3a_twitter_roberta=0.024 | feels sick, cross, tired &amp; frustrated.  And I've not even made it to the supermarket yet |
