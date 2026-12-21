# Early Warning for Polymarket Price Shocks

*Andy Kuang · Roy Tai · Brian Chiu*

## The problem

[Polymarket](https://polymarket.com) is a prediction market where people bet on real-world events. A "YES" share pays $1 if the event happens and $0 if it doesn't, so its price works like the crowd's probability: a price of 40¢ means people think there's about a 40% chance.

Most of the time these prices drift slowly. Sometimes, though, a price jumps 15 points or more in a single day, say from 40¢ to 55¢. We call these jumps **shocks**, and we asked one question:

> **Looking only at the last 48 hours of trading, can we tell whether a market is about to have a shock in the next 24 hours?**

We don't try to predict which way the price will move or who wins. We only predict whether a big move is coming. That's useful for anyone watching thousands of markets at once and deciding where to look first.

## How we did it

**Data.** We used the [Polymarket Quant Bench](https://huggingface.co/datasets/smf-ulm/polymarket-quant-bench) dataset: about 37,000 markets and 12.7 million hourly price records from March 2023 to January 2026. After keeping only clean yes/no markets with enough history, we had about 186,000 examples. Each example is a 48-hour snapshot of one market, labeled by whether a shock followed.

**Keeping it honest.** We split the data by time: older markets for training, newer ones for testing. That way the model never learns from the future. We also dropped each market's final two days, when prices naturally snap to $0 or $1 as the event resolves.

**Models.** We compared three approaches:
1. **Simple rules**, such as "markets that moved a lot recently will move again."
2. **Classical machine learning** (logistic regression and gradient boosting) on 28 summary statistics of each 48-hour window.
3. **A temporal CNN**, a small neural network that reads the 48 hours in order instead of summarizing them.

## What we found

We scored each model by **average precision**: how well it puts the markets that really did shock at the top of its list. A random guess scores about 0.06.

| Model | Score |
|---|---|
| Gradient boosting | **0.40** |
| Temporal CNN | 0.37 |
| Logistic regression | 0.31 |
| Best simple rule | 0.29 |

- **Shocks are partly predictable.** If the best model flags its top 10% of markets, about 1 in 3 of them really shock (6× the normal rate), and those flagged markets contain about 60% of all shocks.
- **Price history matters most.** Adding detailed trading data such as volume and buy/sell activity didn't make the models better.
- **Simpler won.** The neural network beat logistic regression, but gradient boosting was still the best.

**Limitations:** many markets trade irregularly, we don't report confidence intervals, related markets can move together, and we haven't tested the model on live markets.

## What's in this repo

- [`Polymarket_Shock_Early_Warning.ipynb`](Polymarket_Shock_Early_Warning.ipynb): the full analysis, from downloading the data to the final results. It was built on Deepnote, so file paths start at `/work`. To run it elsewhere, change `root` in the first code cell.
- [`Polymarket_Shock_Early_Warning_Slides.pdf`](Polymarket_Shock_Early_Warning_Slides.pdf): our presentation. Slide template by [Slidesgo](https://slidesgo.com).
