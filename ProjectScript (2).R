library(rpart)
library(rpart.plot)
library(caret)
library(e1071)

# Read data
mushrooms <- read.csv("mushrooms.csv", stringsAsFactors = TRUE) 
set.seed(12345)

# Check dimensions and summary
dim(mushrooms)
summary(mushrooms)

# Convert all columns to factors (if not already)
mushrooms[] <- lapply(mushrooms, factor)

# Check class labels
unique(mushrooms$class)

# Convert all columns to factors with readable labels
mushrooms$class <- factor(mushrooms$class, levels = c("e", "p"), labels = c("Edible", "Poisonous"))
mushrooms$cap.shape <- factor(mushrooms$cap.shape, 
                              levels = c("b", "c", "x", "f", "k", "s"), 
                              labels = c("bell", "conical", "convex", "flat", "knobbed", "sunken"))
mushrooms$cap.surface <- factor(mushrooms$cap.surface, 
                                levels = c("f", "g", "y", "s"), 
                                labels = c("fibrous", "grooves", "scaly", "smooth"))
mushrooms$cap.color <- factor(mushrooms$cap.color, 
                              levels = c("n", "b", "c", "g", "r", "p", "u", "e", "w", "y"), 
                              labels = c("brown", "buff", "cinnamon", "gray", "green", 
                                         "pink", "purple", "red", "white", "yellow"))
mushrooms$bruises <- factor(mushrooms$bruises, levels = c("t", "f"), labels = c("bruises", "no"))
mushrooms$odor <- factor(mushrooms$odor, 
                         levels = c("a", "l", "c", "y", "f", "m", "n", "p", "s"), 
                         labels = c("almond", "anise", "creosote", "fishy", "foul", 
                                    "musty", "none", "pungent", "spicy"))
mushrooms$gill.attachment <- factor(mushrooms$gill.attachment, levels = c("a", "d", "f", "n"), 
                                    labels = c("attached", "descending", "free", "notched"))
mushrooms$gill.spacing <- factor(mushrooms$gill.spacing, levels = c("c", "w", "d"), 
                                 labels = c("close", "crowded", "distant"))
mushrooms$gill.size <- factor(mushrooms$gill.size, levels = c("b", "n"), labels = c("broad", "narrow"))
mushrooms$gill.color <- factor(mushrooms$gill.color, 
                               levels = c("k", "n", "b", "h", "g", "r", "o", "p", 
                                          "u", "e", "w", "y"), 
                               labels = c("black", "brown", "buff", "chocolate", 
                                          "gray", "green", "orange", "pink", 
                                          "purple", "red", "white", "yellow"))
mushrooms$stalk.shape <- factor(mushrooms$stalk.shape, levels = c("e", "t"), 
                                labels = c("enlarging", "tapering"))
mushrooms$stalk.root <- factor(mushrooms$stalk.root, levels = c("b", "c", "u", "e", "?"), 
                               labels = c("bulbous", "club", "cup", "equal", "missing"))
mushrooms$stalk.surface.above.ring <- factor(mushrooms$stalk.surface.above.ring, 
                                             levels = c("f", "y", "k", "s"), 
                                             labels = c("fibrous", "scaly", "silky", "smooth"))
mushrooms$stalk.surface.below.ring <- factor(mushrooms$stalk.surface.below.ring, 
                                             levels = c("f", "y", "k", "s"), 
                                             labels = c("fibrous", "scaly", "silky", "smooth"))
mushrooms$stalk.color.above.ring <- factor(mushrooms$stalk.color.above.ring, 
                                           levels = c("n", "b", "c", "g", "o", "p", 
                                                      "e", "w", "y"), 
                                           labels = c("brown", "buff", "cinnamon", "gray", 
                                                      "orange", "pink", "red", "white", "yellow"))
mushrooms$stalk.color.below.ring <- factor(mushrooms$stalk.color.below.ring, 
                                           levels = c("n", "b", "c", "g", "o", "p", 
                                                      "e", "w", "y"), 
                                           labels = c("brown", "buff", "cinnamon", "gray", 
                                                      "orange", "pink", "red", "white", "yellow"))
mushrooms$veil.type <- factor(mushrooms$veil.type, levels = c("p", "u"), 
                              labels = c("partial", "universal"))
mushrooms$veil.color <- factor(mushrooms$veil.color, 
                               levels = c("n", "o", "w", "y"), 
                               labels = c("brown", "orange", "white", "yellow"))
mushrooms$ring.number <- factor(mushrooms$ring.number, levels = c("n", "o", "t"), 
                                labels = c("none", "one", "two"))
mushrooms$ring.type <- factor(mushrooms$ring.type, 
                              levels = c("c", "e", "f", "l", "n", "p", "s", "z"), 
                              labels = c("cobwebby", "evanescent", "flaring", "large", 
                                         "none", "pendant", "sheathing", "zone"))
mushrooms$spore.print.color <- factor(mushrooms$spore.print.color, 
                                      levels = c("k", "n", "b", "h", "r", "o", "u", 
                                                 "w", "y"), 
                                      labels = c("black", "brown", "buff", "chocolate", 
                                                 "green", "orange", "purple", "white", "yellow"))
mushrooms$population <- factor(mushrooms$population, 
                               levels = c("a", "c", "n", "s", "v", "y"), 
                               labels = c("abundant", "clustered", "numerous", 
                                          "scattered", "several", "solitary"))
mushrooms$habitat <- factor(mushrooms$habitat, 
                            levels = c("g", "l", "m", "p", "u", "w", "d"), 
                            labels = c("grasses", "leaves", "meadows", "paths", 
                                       "urban", "waste", "woods"))

# Add data splitting and model creation
trainIndex <- createDataPartition(mushrooms$class, p=0.8, list=FALSE)
trainData <- mushrooms[trainIndex,]
testData <- mushrooms[-trainIndex,]

# Create the decision tree model
mushroom_model <- rpart(class ~ ., data=trainData, method="class")

# Plot the decision tree
rpart.plot(mushroom_model, extra=2, under=TRUE, box.palette="RdYlGn")

# Make predictions on test data
predictions <- predict(mushroom_model, newdata=testData, type="class")

# Create confusion matrix
confMatrix <- confusionMatrix(predictions, testData$class)
print(confMatrix)

accuracy <- sum(diag(confMatrix$table)) / sum(confMatrix$table)
print(paste("Accuracy:", round(accuracy * 100, 2), "%"))

install.packages("naivebayes")
library(naivebayes)

nb_model <- naive_bayes(class ~ ., data = trainData)
nb_predictions <- predict(nb_model, newdata = testData)

nb_confMatrix <- confusionMatrix(nb_predictions, testData$class)
print(nb_confMatrix)

barplot(mushroom_model$variable.importance, 
        las = 2, 
        main = "Variable Importance (Decision Tree)",
        col = "skyblue")