# export_for_app.R
# Run this at the END of the report (after the "save-results" chunk), or paste it into a chunk
# with eval=TRUE. It creates everything the app needs, including the DNN weights (so the app
# needs no Python), a slimmer model file, and a check that the R forward pass reproduces Keras.

app_dir <- file.path(output_directory, "app_package")
dir.create(file.path(app_dir, "dnn_weights"), recursive = TRUE, showWarnings = FALSE)

# 1. DNN weights -> CSV (W1,b1,W2,b2,... for any number of hidden layers)
w <- keras3::get_weights(dnn_model)
for (i in seq_len(length(w) / 2)) {
  write.table(w[[2 * i - 1]], file.path(app_dir, "dnn_weights", sprintf("W%d.csv", i)),
              sep = ",", row.names = FALSE, col.names = FALSE)
  write.table(matrix(as.numeric(w[[2 * i]]), nrow = 1),
              file.path(app_dir, "dnn_weights", sprintf("b%d.csv", i)),
              sep = ",", row.names = FALSE, col.names = FALSE)
}

# 2. Check: the pure-R forward pass must match Keras on the test set
n_layers <- length(w) / 2
h <- x_test
for (i in seq_len(n_layers - 1)) h <- pmax(sweep(h %*% w[[2 * i - 1]], 2, as.numeric(w[[2 * i]]), "+"), 0)
r_prob <- as.numeric(plogis(h %*% w[[2 * n_layers - 1]] + as.numeric(w[[2 * n_layers]])[1]))
max_difference <- max(abs(r_prob - as.numeric(predict(dnn_model, x_test, verbose = 0))))
cat("Largest difference between the R forward pass and Keras:", max_difference, "\n")
stopifnot(max_difference < 1e-4)

# 3. Slimmer model file (the recipe does not need to keep the training data)
slim_recipe <- prepped_recipe
slim_recipe$template <- NULL
saveRDS(
  list(
    logistic_model = logistic_model, svm_model = svm_model, preprocessing_recipe = slim_recipe,
    logistic_threshold = logistic_threshold$Threshold, svm_threshold = svm_threshold$Threshold,
    dnn_threshold = dnn_threshold$Threshold, predictor_names = predictor_names
  ),
  file.path(app_dir, "statistical_learning_models.rds"), compress = "xz"
)
# (If bake() complains after this change, copy the original statistical_learning_models.rds instead.)

# 4. Held-out sessions for the "load an unseen test session" button, and the test table
set.seed(SEED)
write.csv(test_raw[sample(nrow(test_raw), min(300, nrow(test_raw))), ],
          file.path(app_dir, "unseen_examples.csv"), row.names = FALSE)
write.csv(test_results, file.path(app_dir, "test_results.csv"), row.names = FALSE)

# 5. Copy app.R into app_dir, then test with shiny::runApp(app_dir)
