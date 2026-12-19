## ue_wage_ratios.R
##
## Re-employment wage ratios for unemployment-to-employment (UE) transitions from the basic monthly CPS, for
## the data month that sets kappa (application cost) for the optimizing search rules.
##
## Method: as the job-to-job wage ratios in Eeckhout_Replication/eeckhout_ee_x_wage_cleaning.R. Pay is asked
## only in the outgoing rotation months, month-in-sample (MISH) 4 and 8, 12 months apart. A person employed at
## MISH 4, unemployed at MISH 7 and employed at MISH 8 made a UE transition between MISH 7 and 8; their ratio is
##     hourly pay at MISH 8 (new job) / hourly pay at MISH 4 (job before the spell),
## the "new wage / wage before the spell" ratio the McCall rule uses.
##
## Wage filters, as elsewhere in the project:
##   - Full time at BOTH jobs: usually 35+ hours a week at the main job (UHRSWORKORG >= 35), as the full-time
##     definition in lifetime_earnings_cps_fulltime.R (FULLPART) and the DWS sample (full-time lost job). Hours
##     that vary (997) or are missing are dropped. Anyone part time before or after the spell is excluded.
##   - Wage and salary workers only (CLASSWKR 20-28), as lifetime_earnings_cps_fte.R; the model has no
##     self-employment.
##   - Hourly pay as lifetime_earnings_cps_fte.R: HOURWAGE for hourly-paid workers (PAIDHOUR = 2), otherwise
##     EARNWEEK / UHRSWORKORG. Top-coded weekly earnings (2884.61) are dropped, as the DWS top codes are.
##   - Age 20+ (the DWS universe).
##   - Ratios clipped to [0.5, 2], as the DWS reservation-wage sample (cps_disc_worker_vignette.Rmd).
##   - Weights: EARNWT at MISH 8 (the earnings weight).
## Imputed pay (QEARNWEE / QHOURWAG allocated at either date) is flagged; summaries are given with and without
## it, since hot-deck imputation replaces the person's own pay change with a donor's.
##
## Samples (MISH 8 observation in 2001-2019):
##   ue_strict  employed MISH 4, unemployed MISH 7, employed MISH 8                    (main sample)
##   eue_any    employed MISH 4, unemployed in any of MISH 5-7, employed MISH 8        (robustness)
##   ee_switch  employed MISH 4-8, different employer at MISH 8 (EMPSAME = 1)          (check vs Eeckhout EE)
##   stayer     employed MISH 4-8, same employer MISH 6-8 (EMPSAME not asked at MISH 5) (nominal pay growth)
##
## Remaining caveats: spells that start and end in the 8 months between MISH 4 and 5 are not seen; a person
## must be observed in every month MISH 4-8.
##
## REQUIRES a new IPUMS-CPS extract of the BASIC MONTHLY samples, Jan 2000 - Dec 2019 (240 samples), with
##   YEAR, MONTH, MISH, CPSIDP, WTFINL, EARNWT, AGE, EMPSTAT, EMPSAME, CLASSWKR, OCC2010,
##   EARNWEEK, HOURWAGE, PAIDHOUR, UHRSWORKORG, QEARNWEE, QHOURWAG
## Case selection to keep it small: MISH 4-8. None of the existing extracts has hours together with EMPSAME and
## EARNWT (cps_00013/14: no hours; cps_00022: no hours, EMPSAME or MISH). Put the .xml/.dat(.gz) in this
## folder and set EXTRACT below.
##
## Writes ONLY to data/behav_params/ue_wage_ratios/:
##   ue_wage_ratio_pairs.rds     one row per linked person: sample flags, filters, ratio, weight, year, OCC2010
##   ue_wage_ratio_summary.csv   weighted quantiles and means by sample, with / without imputed pay
##   ue_wage_ratio_by_year.csv   weighted median and mean ratio by year and sample, with counts
##   ue_wage_ratio_hist.png      distribution of ratios by sample
##   ue_wage_ratios_ue_strict.csv  main UE sample (ratio, weight, year, occ2010), read by opt_search_kappa_data.py
##
## Run from the repo root:  Rscript data/behav_params/ue_wage_ratios/ue_wage_ratios.R

suppressPackageStartupMessages({
  library(ipumsr)
  library(data.table)
  library(here)
  library(ggplot2)
})

OUT <- here("data/behav_params/ue_wage_ratios")
EXTRACT <- "cps_000XX"              # TODO: the new basic-monthly extract (file stem), placed in OUT
PAIR_END_YEARS <- c(2001, 2019)     # year of the MISH 8 observation
TOPCODE_WEEK <- 2884.61
FT_HOURS <- 35
CLIP <- c(0.5, 2)
VARS <- c("YEAR", "MONTH", "MISH", "CPSIDP", "WTFINL", "EARNWT", "AGE", "EMPSTAT", "EMPSAME", "CLASSWKR",
          "OCC2010", "EARNWEEK", "HOURWAGE", "PAIDHOUR", "UHRSWORKORG", "QEARNWEE", "QHOURWAG")

.out <- function(f) {               # refuse to write anywhere but OUT
  p <- normalizePath(file.path(OUT, f), mustWork = FALSE)
  stopifnot(startsWith(p, normalizePath(OUT)))
  p
}

# --- Read (chunked; MISH 4-8, persons linked across months only) -------------------------------------------
ddi <- read_ipums_ddi(file.path(OUT, paste0(EXTRACT, ".xml")))
missing_vars <- setdiff(VARS, ddi$var_info$var_name)
if (length(missing_vars)) stop("extract lacks: ", paste(missing_vars, collapse = ", "))
cb <- IpumsDataFrameCallback$new(function(x, pos) {
  x <- as.data.table(zap_ipums_attributes(x))
  x[YEAR >= PAIR_END_YEARS[1] - 1 & YEAR <= PAIR_END_YEARS[2] & MISH %in% 4:8 & CPSIDP != 0]
})
d <- as.data.table(read_ipums_micro_chunked(ddi, callback = cb, chunk_size = 2e6,
                                            vars = tidyselect::all_of(VARS), verbose = FALSE))
setnames(d, tolower(names(d)))
d <- unique(d, by = c("cpsidp", "year", "month"))
d[, t := year * 12L + month]
d[, emp := empstat %in% c(10, 12)]
d[, unemp := empstat %in% c(20, 21, 22)]
message(sprintf("%s person-months, %s persons", format(nrow(d), big.mark = ","),
                format(uniqueN(d$cpsidp), big.mark = ",")))

# --- Pay at MISH 4 and 8, with the wage filters -------------------------------------------------------------
e <- d[mish %in% c(4, 8) & emp]
e[, full_time := uhrsworkorg >= FT_HOURS & uhrsworkorg < 997]
e[, wage_salary := classwkr %in% 20:28]
e[, hourly := fcase(
  paidhour == 2 & hourwage > 0 & hourwage < 99, hourwage,
  earnweek > 0 & earnweek < TOPCODE_WEEK & uhrsworkorg > 0 & uhrsworkorg < 997, earnweek / uhrsworkorg,
  default = NA_real_)]
e[, imputed := qearnwee %in% 1:9 | qhourwag %in% 1:9]
e[, ok := full_time & wage_salary & !is.na(hourly) & age >= 20 & earnwt > 0]
message(sprintf("employed MISH 4/8 obs: %s; passing filters: %.1f%% (full time %.1f%%, wage/salary %.1f%%, pay %.1f%%)",
                format(nrow(e), big.mark = ","), 100 * mean(e$ok), 100 * mean(e$full_time, na.rm = TRUE),
                100 * mean(e$wage_salary), 100 * mean(!is.na(e$hourly))))
e <- e[ok == TRUE, .(cpsidp, t, mish, hourly, earnwt, imputed, occ2010)]

pairs <- merge(e[mish == 4, !"mish"], e[mish == 8, !"mish"][, t := t - 12L],
               by = c("cpsidp", "t"), suffixes = c("_4", "_8"))
setnames(pairs, "t", "t4")
pairs[, year := (t4 + 12L - 1L) %/% 12L]     # calendar year of the MISH 8 observation
pairs <- pairs[year >= PAIR_END_YEARS[1] & year <= PAIR_END_YEARS[2]]

# Status in MISH 5, 6, 7 (t4 + 9, 10, 11) and employer change at MISH 8 (t4 + 12)
s <- d[, .(cpsidp, t, emp, unemp, empsame)]
for (k in 9:12) {
  sk <- copy(s)[, t := t - k]
  setnames(sk, c("emp", "unemp", "empsame"), paste0(c("emp", "unemp", "empsame"), "_", k))
  pairs <- merge(pairs, sk, by.x = c("cpsidp", "t4"), by.y = c("cpsidp", "t"), all.x = TRUE)
}
pairs <- pairs[!is.na(emp_9) & !is.na(emp_10) & !is.na(emp_11)]   # observed in every month MISH 5-7

pairs[, `:=`(
  ue_strict = unemp_11,
  eue_any   = unemp_9 | unemp_10 | unemp_11,
  ee_switch = emp_9 & emp_10 & emp_11 & empsame_12 == 1,
  stayer    = emp_9 & emp_10 & emp_11 & empsame_10 == 2 & empsame_11 == 2 & empsame_12 == 2
)]
pairs[, ratio := hourly_8 / hourly_4]
pairs[, clipped := ratio >= CLIP[1] & ratio <= CLIP[2]]
pairs[, imputed := imputed_4 | imputed_8]
pairs[, weight := earnwt_8]

# --- Summaries ---------------------------------------------------------------------------------------------
wq <- function(x, w, p) {                     # weighted quantile
  o <- order(x); x <- x[o]; w <- w[o]; cw <- cumsum(w) / sum(w)
  sapply(p, function(q) x[which(cw >= q)[1]])
}
samples <- c("ue_strict", "eue_any", "ee_switch", "stayer")
long <- rbindlist(lapply(samples, function(sm)
  pairs[get(sm) == TRUE & clipped, .(sample = sm, year, ratio, weight, imputed, occ2010_4)]))
# nominal 12-month pay growth of same-employer stayers, by year: deflator for the other samples
growth <- long[sample == "stayer" & !imputed, .(stayer_growth = wq(ratio, weight, 0.5)), by = year]
long <- merge(long, growth, by = "year")
long[, ratio_defl := ratio / stayer_growth]

P <- c(0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95)
summarise_ratios <- function(x) x[, c(list(n = .N,
                                           mean_ratio = weighted.mean(ratio, weight),
                                           share_below_1 = weighted.mean(ratio < 1, weight),
                                           mean_ratio_defl = weighted.mean(ratio_defl, weight),
                                           median_ratio_defl = wq(ratio_defl, weight, 0.5)),
                                      setNames(as.list(wq(ratio, weight, P)), paste0("p", P * 100))), by = sample]
summ <- rbind(summarise_ratios(long)[, imputed_pay := "kept"],
              summarise_ratios(long[!imputed])[, imputed_pay := "dropped"])
by_year <- long[!imputed, .(n = .N, median_ratio = wq(ratio, weight, 0.5), mean_ratio = weighted.mean(ratio, weight)),
                by = .(sample, year)][order(sample, year)]

saveRDS(pairs, .out("ue_wage_ratio_pairs.rds"))
# Main sample for the McCall reservation wage in the data month (calibration_remote/opt_search_kappa_data.py):
# UE (strict), full time at both jobs, imputed pay dropped, ratios in [0.5, 2]
fwrite(long[sample == "ue_strict" & !imputed, .(ratio, weight, year, occ2010 = occ2010_4)],
       .out("ue_wage_ratios_ue_strict.csv"))
fwrite(summ, .out("ue_wage_ratio_summary.csv"))
fwrite(by_year, .out("ue_wage_ratio_by_year.csv"))

g <- ggplot(long[!imputed], aes(x = ratio, weight = weight, colour = sample)) +
  geom_density(adjust = 1.5) +
  geom_vline(xintercept = 1, linetype = "dashed", colour = "grey50") +
  labs(x = "Hourly Pay at MISH 8 / Hourly Pay at MISH 4 (Full-Time, Imputed Pay Dropped)", y = "Density",
       colour = "Sample", title = "Re-Employment Wage Ratios, CPS 2001-2019") +
  theme_minimal() + theme(legend.position = "bottom")
ggsave(.out("ue_wage_ratio_hist.png"), g, width = 8, height = 5, dpi = 200)

print(summ)
message(sprintf("pairs: %d linked; %d UE (strict), outside [%.1f, %.1f]: %.1f%% of UE",
                nrow(pairs), pairs[, sum(ue_strict)], CLIP[1], CLIP[2],
                100 * pairs[ue_strict == TRUE, mean(!clipped)]))
message("wrote ue_wage_ratio_pairs.rds, ue_wage_ratio_summary.csv, ue_wage_ratio_by_year.csv, ",
        "ue_wage_ratio_hist.png to ", OUT)
