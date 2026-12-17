# Online Shoppers' Purchase Intention: Shiny application
#
# Files needed in this folder:
#   app.R
#   statistical_learning_models.rds   (logistic regression, SVM, recipe, thresholds)
#   dnn_weights/                      (W1.csv, b1.csv, W2.csv, b2.csv, ...: weights of the saved DNN)
# Optional:
#   unseen_examples.csv               (held-out test sessions for the "load example" button)
#   test_results.csv                  (test-set comparison shown on the About tab)
#
# The neural network is evaluated directly in R from its saved weights, so the app needs
# no Python, TensorFlow or Keras and can be hosted on any R-capable Shiny service.

library(shiny)
library(recipes)
library(e1071)

# ---------------------------------------------------------------------------
# 1. Load saved objects
# ---------------------------------------------------------------------------
saved <- readRDS("statistical_learning_models.rds")

needed <- c("logistic_model", "svm_model", "preprocessing_recipe", "logistic_threshold",
            "svm_threshold", "dnn_threshold", "predictor_names")
if (!all(needed %in% names(saved))) {
  stop("The model file is missing: ", paste(setdiff(needed, names(saved)), collapse = ", "))
}
predictors <- saved$predictor_names

read_weights <- function(file) {
  as.matrix(read.csv(file.path("dnn_weights", file), header = FALSE))
}
n_layers <- length(list.files("dnn_weights", pattern = "^W[0-9]+\\.csv$"))
if (n_layers < 2) stop("No DNN weight files found in the dnn_weights folder.")
dnn_W <- lapply(seq_len(n_layers), function(i) read_weights(sprintf("W%d.csv", i)))
dnn_b <- lapply(seq_len(n_layers), function(i) as.numeric(read_weights(sprintf("b%d.csv", i))))
if (nrow(dnn_W[[1]]) != length(predictors)) {
  stop("The DNN weights expect ", nrow(dnn_W[[1]]), " predictors but the recipe supplies ",
       length(predictors), ".")
}

# Forward pass of the saved network: ReLU hidden layers (dropout is inactive at prediction),
# then a sigmoid output unit.
dnn_probability <- function(x) {
  h <- x
  for (i in seq_len(n_layers - 1)) h <- pmax(sweep(h %*% dnn_W[[i]], 2, dnn_b[[i]], "+"), 0)
  as.numeric(plogis(h %*% dnn_W[[n_layers]] + dnn_b[[n_layers]][1]))
}

examples     <- if (file.exists("unseen_examples.csv")) read.csv("unseen_examples.csv", stringsAsFactors = FALSE) else NULL
test_results <- if (file.exists("test_results.csv")) read.csv("test_results.csv", stringsAsFactors = FALSE) else NULL

# ---------------------------------------------------------------------------
# 2. Input definitions (only categories seen in training are offered)
# ---------------------------------------------------------------------------
month_levels   <- c("Feb", "Mar", "May", "June", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
visitor_levels <- c("Returning_Visitor", "New_Visitor", "Other")
numeric_inputs <- c("Administrative", "Administrative_Duration", "Informational",
                    "Informational_Duration", "ProductRelated", "ProductRelated_Duration",
                    "BounceRates", "ExitRates", "SpecialDay")
select_inputs  <- c("Month", "OperatingSystems", "Browser", "Region", "TrafficType", "VisitorType")

# ---------------------------------------------------------------------------
# 3. Prediction pipeline (same recipe and models as in the report)
# ---------------------------------------------------------------------------
as_raw_sessions <- function(d) {
  weekend <- d$Weekend %in% c(TRUE, "TRUE", "Weekend")
  data.frame(
    Administrative          = as.numeric(d$Administrative),
    Administrative_Duration = as.numeric(d$Administrative_Duration),
    Informational           = as.numeric(d$Informational),
    Informational_Duration  = as.numeric(d$Informational_Duration),
    ProductRelated          = as.numeric(d$ProductRelated),
    ProductRelated_Duration = as.numeric(d$ProductRelated_Duration),
    BounceRates             = as.numeric(d$BounceRates),
    ExitRates               = as.numeric(d$ExitRates),
    PageValues              = 0,   # excluded from the models; the recipe only needs the column to exist
    SpecialDay              = as.numeric(d$SpecialDay),
    Month            = factor(as.character(d$Month), levels = month_levels),
    OperatingSystems = factor(as.character(d$OperatingSystems), levels = as.character(1:8)),
    Browser          = factor(as.character(d$Browser), levels = as.character(1:13)),
    Region           = factor(as.character(d$Region), levels = as.character(1:9)),
    TrafficType      = factor(as.character(d$TrafficType), levels = as.character(1:20)),
    VisitorType      = factor(as.character(d$VisitorType), levels = visitor_levels),
    Weekend          = factor(ifelse(weekend, "Weekend", "Weekday"), levels = c("Weekday", "Weekend"))
  )
}

check_inputs <- function(d) {
  num <- d[numeric_inputs]
  if (any(vapply(num, function(v) {
    z <- suppressWarnings(as.numeric(v))
    anyNA(z) || any(!is.finite(z))
  }, logical(1)))) {
    return("Please enter finite numeric values in every numeric field.")
  }
  if (any(vapply(d[c("Administrative", "Administrative_Duration", "Informational",
                     "Informational_Duration", "ProductRelated", "ProductRelated_Duration")],
                 function(v) any(as.numeric(v) < 0), logical(1)))) {
    return("Page counts and durations cannot be negative.")
  }
  if (any(as.numeric(d$BounceRates) < 0 | as.numeric(d$BounceRates) > 1 |
          as.numeric(d$ExitRates) < 0 | as.numeric(d$ExitRates) > 1)) {
    return("Bounce and exit rates must lie between 0 and 1.")
  }
  allowed <- list(
    Month            = month_levels,
    OperatingSystems = as.character(1:8),
    Browser          = as.character(1:13),
    Region           = as.character(1:9),
    TrafficType      = as.character(1:20),
    VisitorType      = visitor_levels,
    Weekend          = c("TRUE", "FALSE", "Weekend", "Weekday")
  )
  for (v in names(allowed)) {
    bad <- unique(as.character(d[[v]])[!(as.character(d[[v]]) %in% allowed[[v]])])
    if (length(bad) > 0) {
      return(paste0("Unseen or invalid value(s) in ", v, ": ", paste(head(bad, 3), collapse = ", "),
                    ". Allowed: ", paste(allowed[[v]], collapse = ", "), "."))
    }
  }
  NULL
}

predict_sessions <- function(d) {
  baked <- recipes::bake(saved$preprocessing_recipe, new_data = as_raw_sessions(d))[, predictors, drop = FALSE]
  x <- as.matrix(baked)
  storage.mode(x) <- "double"
  if (any(!is.finite(x))) stop("The processed input contains missing or non-finite values.")

  link <- suppressWarnings(predict(saved$logistic_model, newdata = baked, type = "link", se.fit = TRUE))
  svm_pred <- predict(saved$svm_model, newdata = baked, probability = TRUE)

  list(
    probability = data.frame(
      logistic = plogis(link$fit),
      svm      = as.numeric(attr(svm_pred, "probabilities")[, "Purchase"]),
      dnn      = dnn_probability(x)
    ),
    logistic_interval = data.frame(lower = plogis(link$fit - 1.96 * link$se.fit),
                                   upper = plogis(link$fit + 1.96 * link$se.fit))
  )
}

model_info <- data.frame(
  key       = c("logistic", "svm", "dnn"),
  label     = c("Logistic regression", "Support vector machine", "Deep neural network"),
  threshold = c(saved$logistic_threshold, saved$svm_threshold, saved$dnn_threshold),
  stringsAsFactors = FALSE
)

# ---------------------------------------------------------------------------
# 4. User interface
# ---------------------------------------------------------------------------
ui <- fluidPage(
  titlePanel("Online Shoppers' Purchase Intention Predictor"),
  tabsetPanel(
    tabPanel(
      "Single session",
      sidebarLayout(
        sidebarPanel(
          width = 4,
          selectInput("primary", "Headline model",
                      choices = setNames(model_info$key, model_info$label), selected = "logistic"),
          if (!is.null(examples)) actionButton("load_example", "Load a random unseen test session"),
          tags$hr(),
          h4("Browsing activity"),
          numericInput("Administrative", "Administrative pages", 1, min = 0, step = 1),
          numericInput("Administrative_Duration", "Administrative duration (seconds)", 0, min = 0),
          numericInput("Informational", "Informational pages", 0, min = 0, step = 1),
          numericInput("Informational_Duration", "Informational duration (seconds)", 0, min = 0),
          numericInput("ProductRelated", "Product-related pages", 10, min = 0, step = 1),
          numericInput("ProductRelated_Duration", "Product-related duration (seconds)", 300, min = 0),
          numericInput("BounceRates", "Bounce rate (0 to 1)", 0.02, min = 0, max = 1, step = 0.001),
          numericInput("ExitRates", "Exit rate (0 to 1)", 0.04, min = 0, max = 1, step = 0.001),
          selectInput("SpecialDay", "Special-day proximity", choices = c(0, 0.2, 0.4, 0.6, 0.8, 1), selected = 0),
          tags$hr(),
          h4("Session characteristics"),
          selectInput("Month", "Month", choices = month_levels, selected = "Nov"),
          selectInput("OperatingSystems", "Operating system", choices = as.character(1:8), selected = "2"),
          selectInput("Browser", "Browser", choices = as.character(1:13), selected = "2"),
          selectInput("Region", "Region", choices = as.character(1:9), selected = "1"),
          selectInput("TrafficType", "Traffic type", choices = as.character(1:20), selected = "2"),
          selectInput("VisitorType", "Visitor type", choices = visitor_levels, selected = "Returning_Visitor"),
          radioButtons("Weekend", "Day type", choices = c("Weekday", "Weekend"), inline = TRUE),
          actionButton("predict", "Predict purchase intention", class = "btn-primary"),
          actionButton("reset", "Reset to default values", class = "btn-default")
        ),
        mainPanel(
          width = 8,
          uiOutput("headline"),
          tags$hr(),
          h4("All three models"),
          tableOutput("comparison"),
          uiOutput("actual_outcome"),
          p(em("A prediction is an estimate based on the training data, not a guarantee of purchase."))
        )
      )
    ),
    tabPanel(
      "Batch (CSV)",
      p("Upload a CSV with the same columns as the UCI dataset (Revenue and PageValues are not required)."),
      fileInput("file", "Choose CSV file", accept = ".csv"),
      downloadButton("download", "Download predictions"),
      br(), br(),
      tableOutput("batch_table")
    ),
    tabPanel(
      "About the models",
      h4("Decision thresholds"),
      p("Each model uses its own probability threshold, chosen on validation data to maximise the F1-score."),
      tableOutput("thresholds"),
      if (!is.null(test_results)) tagList(h4("Held-out test performance"), tableOutput("test_table")),
      p("`PageValues` is not requested: it was excluded from the models because it is closely related to the outcome.")
    )
  )
)

# ---------------------------------------------------------------------------
# 5. Server
# ---------------------------------------------------------------------------
server <- function(input, output, session) {

  loaded <- reactiveVal(NULL)
  reset_counter <- reactiveVal(0L)

  observeEvent(input$reset, {
    updateSelectInput(session, "primary", selected = "logistic")

    updateNumericInput(session, "Administrative", value = 1)
    updateNumericInput(session, "Administrative_Duration", value = 0)
    updateNumericInput(session, "Informational", value = 0)
    updateNumericInput(session, "Informational_Duration", value = 0)
    updateNumericInput(session, "ProductRelated", value = 10)
    updateNumericInput(session, "ProductRelated_Duration", value = 300)
    updateNumericInput(session, "BounceRates", value = 0.02)
    updateNumericInput(session, "ExitRates", value = 0.04)
    updateSelectInput(session, "SpecialDay", selected = "0")

    updateSelectInput(session, "Month", selected = "Nov")
    updateSelectInput(session, "OperatingSystems", selected = "2")
    updateSelectInput(session, "Browser", selected = "2")
    updateSelectInput(session, "Region", selected = "1")
    updateSelectInput(session, "TrafficType", selected = "2")
    updateSelectInput(session, "VisitorType", selected = "Returning_Visitor")
    updateRadioButtons(session, "Weekend", selected = "Weekday")

    loaded(NULL)
    reset_counter(reset_counter() + 1L)
  }, ignoreInit = TRUE)

  observeEvent(input$load_example, {
    r <- examples[sample(nrow(examples), 1), ]
    for (v in c(numeric_inputs[numeric_inputs != "SpecialDay"])) updateNumericInput(session, v, value = as.numeric(r[[v]]))
    for (v in c("SpecialDay", select_inputs)) updateSelectInput(session, v, selected = as.character(r[[v]]))
    updateRadioButtons(session, "Weekend", selected = if (r$Weekend %in% c(TRUE, "TRUE", "Weekend")) "Weekend" else "Weekday")
    loaded(r)
  })

  current <- reactive({
    d <- lapply(c(numeric_inputs, select_inputs, "Weekend"), function(v) input[[v]])
    names(d) <- c(numeric_inputs, select_inputs, "Weekend")
    as.data.frame(d, stringsAsFactors = FALSE)
  })

  result <- eventReactive(input$predict, {
    d <- current()
    msg <- check_inputs(d)
    if (!is.null(msg)) return(list(error = msg))
    tryCatch(
      c(predict_sessions(d), list(error = NULL, reset_id = reset_counter())),
      error = function(e) list(error = conditionMessage(e), reset_id = reset_counter())
    )
  })

  output$headline <- renderUI({
    if (input$predict == 0) return(p("Enter the session characteristics, then click 'Predict purchase intention'."))
    r <- result()
    if (is.null(r$reset_id) || r$reset_id != reset_counter()) {
      return(p("Default values restored. Click 'Predict purchase intention' to calculate a new prediction."))
    }
    if (!is.null(r$error)) return(div(style = "color:#b00020;", strong("Cannot predict: "), r$error))
    k <- input$primary
    prob <- r$probability[[k]]
    thr  <- model_info$threshold[model_info$key == k]
    buy  <- prob >= thr
    tagList(
      h4(model_info$label[model_info$key == k]),
      h2(sprintf("%.1f%% estimated purchase probability", 100 * prob)),
      div(style = "background:#e9ecef;border-radius:6px;height:20px;max-width:480px;",
          div(style = sprintf("background:%s;width:%.1f%%;height:100%%;border-radius:6px;",
                              if (buy) "#F58518" else "#4C78A8", 100 * prob))),
      h3(paste("Predicted outcome:", if (buy) "PURCHASE" else "NO PURCHASE")),
      if (k == "logistic") p(sprintf("95%% interval for the probability: %.1f%% to %.1f%%",
                                     100 * r$logistic_interval$lower, 100 * r$logistic_interval$upper)),
      p(sprintf("Decision threshold: %.2f", thr))
    )
  })

  output$comparison <- renderTable({
    req(input$predict > 0)
    r <- result()
    req(!is.null(r$reset_id), r$reset_id == reset_counter(), is.null(r$error))
    data.frame(
      Model = model_info$label,
      `Purchase probability` = sprintf("%.1f%%", 100 * unlist(r$probability[model_info$key])),
      Threshold = sprintf("%.2f", model_info$threshold),
      Prediction = ifelse(unlist(r$probability[model_info$key]) >= model_info$threshold, "Purchase", "No Purchase"),
      check.names = FALSE
    )
  })

  output$actual_outcome <- renderUI({
    r <- loaded(); req(r, input$predict > 0)
    d <- current()
    same <- all(vapply(numeric_inputs[numeric_inputs != "SpecialDay"],
                       function(v) isTRUE(all.equal(as.numeric(d[[v]]), as.numeric(r[[v]]))), logical(1))) &&
      all(vapply(c("SpecialDay", select_inputs), function(v) identical(as.character(d[[v]]), as.character(r[[v]])), logical(1)))
    if (!same) return(NULL)
    p(strong("Recorded outcome of this unseen test session: "), as.character(r$Revenue))
  })

  output$thresholds <- renderTable({
    data.frame(Model = model_info$label, Threshold = sprintf("%.2f", model_info$threshold))
  })
  output$test_table <- renderTable({
    num <- vapply(test_results, is.numeric, logical(1))
    test_results[num] <- lapply(test_results[num], round, 4)
    test_results
  })

  batch <- reactive({
    req(input$file)
    d <- read.csv(input$file$datapath, stringsAsFactors = FALSE)
    need <- c(numeric_inputs, select_inputs, "Weekend")
    validate(need(all(need %in% names(d)), paste("Missing columns:", paste(setdiff(need, names(d)), collapse = ", "))))
    validate(need(is.null(check_inputs(d)), check_inputs(d)))
    p <- predict_sessions(d)$probability
    out <- d
    out$Logistic_Probability <- round(p$logistic, 4)
    out$SVM_Probability      <- round(p$svm, 4)
    out$DNN_Probability      <- round(p$dnn, 4)
    out$Logistic_Prediction  <- ifelse(p$logistic >= model_info$threshold[1], "Purchase", "No Purchase")
    out$SVM_Prediction       <- ifelse(p$svm >= model_info$threshold[2], "Purchase", "No Purchase")
    out$DNN_Prediction       <- ifelse(p$dnn >= model_info$threshold[3], "Purchase", "No Purchase")
    out
  })
  output$batch_table <- renderTable(head(batch(), 50))
  output$download <- downloadHandler(
    filename = function() "predictions.csv",
    content  = function(file) write.csv(batch(), file, row.names = FALSE)
  )
}

shinyApp(ui, server)
