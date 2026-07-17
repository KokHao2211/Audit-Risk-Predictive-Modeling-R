#install necessary packages
install.packages(c("dplyr","tidyverse","pROC","caret", "corrplot", "FactoMineR", "factoextra","tree","e1071","MASS","kknn"))
library(dplyr)
library(tidyverse)
library(corrplot)
library(FactoMineR)
library(factoextra)
library(pROC)
library(caret)
library(tree)
library(e1071)
library(MASS)
library(kknn)

setwd("C:/Users/LENOVO/OneDrive - Universiti Tunku Abdul Rahman/1UTAR/OneDrive - Universiti Tunku Abdul Rahman/1UTAR/Year 3 Sem 1/Predictive Modelling/Assignment/audit_data")

#load datasets
train <- read.csv("audit_risk.csv")
test <- read.csv("trial.csv")

#check data structure
str(train)
str(test)

#rename test columns
test <- test %>%
  rename(
    Score_A = SCORE_A,
    Score_B = SCORE_B,
    District_Loss = District,
    PROB = LOSS_SCORE,
    Prob = History_score,
    Score_MV = MONEY_Marks
  )

#fix scaling difference
test$Score_A <- test$Score_A /10
test$Score_B <- test$Score_B /10
test$Score_MV <- test$Score_MV / 10
test$PROB <- test$PROB /10
test$Prob <- test$Prob /10

#check for missing value
colSums(is.na(train))
colSums(is.na(test))
#handle missing value
train$Money_Value[is.na(train$Money_Value)] <- median(train$Money_Value, na.rm=TRUE)
test$Money_Value[is.na(test$Money_Value)] <- median(test$Money_Value, na.rm=TRUE)

#handle duplication
head(train)
train <- train %>% dplyr::select(-Score_B.1)
any(duplicated(colnames(train)))

#keep only common variables
common_cols <- intersect(colnames(train), colnames(test))
train_clean <- train[, common_cols]
test_clean <- test[, common_cols]

#data preprocessing
#convert risk to be treated as target variable
train$Risk <- as.factor(train$Risk)
test$Risk <- as.factor(test$Risk)
#convert LOCATION_ID to be treated as categorical variable
train$LOCATION_ID <- as.factor(train$LOCATION_ID)
test$LOCATION_ID <- as.factor(test$LOCATION_ID)

###########################
#Unsupervised modeling
#EDA
#summary statistics
numeric_vars <- train_clean %>% dplyr::select(where(is.numeric))
summary(numeric_vars)

#distribution visualisation
ggplot(train_clean, aes(x=Risk)) +
  geom_bar(fill="steelblue") +
  ggtitle("Distribution of Risk Classes")

#histogram
numeric_vars %>%
  gather(key="Variable", value="Value") %>%
  ggplot(aes(x=Value)) +
  geom_histogram(bins=30, fill="skyblue", color="black") +
  facet_wrap(~Variable, scales="free") +
  theme_minimal()

#correlation analysis
corr_matrix <- cor(numeric_vars)
corrplot(corr_matrix, method="color", tl.cex=0.7)

#outlier detection
numeric_vars %>%
  gather(key = "Variable", value = "Value") %>%
  ggplot(aes(x = "", y = Value)) +
  geom_boxplot(fill = "orange") +
  facet_wrap(~Variable, scales = "free") +
  theme(axis.text.x = element_blank())

#PCA
#remove categorical columns before PCA
pca_data <- train_clean %>% dplyr::select(where(is.numeric)) %>% dplyr::select(-Risk)
#standardize variable
pca_data <- scale(pca_data)

#run PCA
pca_model <- prcomp(pca_data, center=TRUE, scale. = TRUE)
summary(pca_model)

#scree plot - variance explained
fviz_eig(pca_model)

#PCA variable contribution
fviz_pca_var(pca_model,
             repel = TRUE,
             col.var = "contrib") +
  ggtitle("PCA Variable Contribution")

#PCA Biplot
fviz_pca_biplot(pca_model, repel = TRUE,
                col.ind = as.factor(train_clean$Risk),
                palette = c("green", "red"),
                addEllipses = TRUE) +
  ggtitle("PCA Biplot Colored by Risk")

#class imbalance check
table(train_clean$Risk)
prop.table(table(train_clean$Risk))
library(cluster)
library(NbClust)
library(dendextend)

train$Risk <- as.factor(train$Risk)
test$Risk <- as.factor(test$Risk)

if("LOCATION_ID" %in% colnames(train)) train$LOCATION_ID <- as.factor(train$LOCATION_ID)
if("LOCATION_ID" %in% colnames(test)) test$LOCATION_ID <- as.factor(test$LOCATION_ID)

common_cols <- intersect(colnames(train), colnames(test))
train_clean <- train[, common_cols]
test_clean <- test[, common_cols]

cluster_data <- train_clean %>%
  dplyr::select(where(is.numeric))

if("Risk" %in% colnames(cluster_data)) {
  cluster_data <- cluster_data %>% dplyr::select(-Risk)
}

if("LOCATION_ID" %in% colnames(cluster_data)) {
  cluster_data <- cluster_data %>% dplyr::select(-LOCATION_ID)
}

cluster_scaled <- scale(cluster_data)

set.seed(123)

fviz_nbclust(cluster_scaled, kmeans, method = "wss") +
  ggtitle("Elbow Method for Optimal K")

fviz_nbclust(cluster_scaled, kmeans, method = "silhouette") +
  ggtitle("Silhouette Method for Optimal K")

gap_stat <- clusGap(cluster_scaled, FUN = kmeans, nstart = 25, K.max = 10, B = 50)
fviz_gap_stat(gap_stat) +
  ggtitle("Gap Statistic for Optimal K")

optimal_k <- 3

set.seed(123)
kmeans_result <- kmeans(cluster_scaled, centers = optimal_k, nstart = 25)

train_clustered <- train_clean
train_clustered$KMeans_Cluster <- as.factor(kmeans_result$cluster)

fviz_cluster(
  kmeans_result,
  data = cluster_scaled,
  ellipse.type = "convex",
  geom = "point",
  repel = TRUE
) +
  ggtitle("K-Means Clustering Results")

km_sil <- silhouette(kmeans_result$cluster, dist(cluster_scaled))
fviz_silhouette(km_sil) +
  ggtitle("Silhouette Plot for K-Means")

mean(km_sil[, 3])

dist_matrix <- dist(cluster_scaled, method = "euclidean")
hc_result <- hclust(dist_matrix, method = "ward.D2")

plot(
  hc_result,
  labels = FALSE,
  hang = -1,
  main = "Hierarchical Clustering Dendrogram"
)

hc_clusters <- cutree(hc_result, k = optimal_k)
train_clustered$HC_Cluster <- as.factor(hc_clusters)

colored_dend <- color_branches(as.dendrogram(hc_result), k = optimal_k)
plot(colored_dend, main = "Hierarchical Clustering Dendrogram (Colored)")

hc_sil <- silhouette(hc_clusters, dist_matrix)
fviz_silhouette(hc_sil) +
  ggtitle("Silhouette Plot for Hierarchical Clustering")

mean(hc_sil[, 3])

table(train_clustered$KMeans_Cluster, train_clustered$HC_Cluster)

comparison <- data.frame(
  Method = c("K-Means", "Hierarchical"),
  Avg_Silhouette = c(mean(km_sil[, 3]), mean(hc_sil[, 3]))
)
comparison

cluster_profile_km <- train_clustered %>%
  group_by(KMeans_Cluster) %>%
  summarise(across(where(is.numeric), mean, na.rm = TRUE))

cluster_profile_km

cluster_profile_hc <- train_clustered %>%
  group_by(HC_Cluster) %>%
  summarise(across(where(is.numeric), mean, na.rm = TRUE))

cluster_profile_hc

if("Risk" %in% colnames(train_clean)) {
  train_clustered$Risk <- train_clean$Risk
  
  km_risk_table <- table(train_clustered$KMeans_Cluster, train_clustered$Risk)
  km_risk_prop <- prop.table(km_risk_table, margin = 1)
  
  hc_risk_table <- table(train_clustered$HC_Cluster, train_clustered$Risk)
  hc_risk_prop <- prop.table(hc_risk_table, margin = 1)
  
  km_risk_table
  km_risk_prop
  hc_risk_table
  hc_risk_prop
  
  ggplot(train_clustered, aes(x = KMeans_Cluster, fill = Risk)) +
    geom_bar(position = "fill") +
    theme_minimal() +
    labs(
      title = "Risk Distribution within K-Means Clusters",
      x = "K-Means Cluster",
      y = "Proportion"
    )
  
  ggplot(train_clustered, aes(x = HC_Cluster, fill = Risk)) +
    geom_bar(position = "fill") +
    theme_minimal() +
    labs(
      title = "Risk Distribution within Hierarchical Clusters",
      x = "Hierarchical Cluster",
      y = "Proportion"
    )
}

pca_vis <- prcomp(cluster_scaled, center = TRUE, scale. = TRUE)
pca_df <- as.data.frame(pca_vis$x[, 1:2])
pca_df$KMeans_Cluster <- train_clustered$KMeans_Cluster
pca_df$HC_Cluster <- train_clustered$HC_Cluster

ggplot(pca_df, aes(x = PC1, y = PC2, color = KMeans_Cluster)) +
  geom_point(size = 2, alpha = 0.7) +
  theme_minimal() +
  ggtitle("K-Means Clusters on PCA Components")

ggplot(pca_df, aes(x = PC1, y = PC2, color = HC_Cluster)) +
  geom_point(size = 2, alpha = 0.7) +
  theme_minimal() +
  ggtitle("Hierarchical Clusters on PCA Components")

##############################################
# Supervised Classification Model Development 
###############################################
performance = function(xtab, desc=""){
  cat("\n", desc,"\n", sep="")
  print(xtab)
  
  ACR = sum(diag(xtab))/sum(xtab)
  CI  = binom.test(sum(diag(xtab)), sum(xtab))$conf.int
  cat("\n        Accuracy :", ACR)
  cat("\n          95% CI : (", CI[1], ",", CI[2], ")\n")
  
  if(nrow(xtab)>2){
    n  = sum(xtab)
    ni = apply(xtab, 1, sum)
    nj = apply(xtab, 2, sum)
    p0 = sum(diag(xtab))/n
    pc = sum(ni * nj)/n^2
    Kappa = (p0 - pc)/(1 - pc)
    cat("\n           Kappa :", Kappa, "\n")
    cat("\nStatistics by Class:\n")
    # Levels of the actual data
    lvls = dimnames(xtab)[[2]]
    sensitivity = c()
    specificity = c()
    ppv         = c()
    npv         = c()
    for(i in 1:length(lvls)) {
      sensitivity[i] = xtab[i,i]/sum(xtab[,i])
      specificity[i] = sum(xtab[-i,-i])/sum(xtab[,-i])
      ppv[i]         = xtab[i,i]/sum(xtab[i,])
      npv[i]         = sum(xtab[-i,-i])/sum(xtab[-i,])
    }
    b = data.frame(rbind(sensitivity,specificity,ppv,npv))
    names(b) = lvls
    print(b)
  } else {
    #names(dimnames(xtab)) = c("Prediction", "Actual")
    TPR = xtab[1,1]/sum(xtab[,1]); TNR = xtab[2,2]/sum(xtab[,2])
    PPV = xtab[1,1]/sum(xtab[1,]); NPV = xtab[2,2]/sum(xtab[2,])
    FPR = 1 - TNR                ; FNR = 1 - TPR
    RandomAccuracy = (sum(xtab[,2])*sum(xtab[2,]) + 
                        sum(xtab[,1])*sum(xtab[1,]))/(sum(xtab)^2)
    Kappa = (ACR - RandomAccuracy)/(1 - RandomAccuracy)
    cat("\n           Kappa :", Kappa, "\n")
    cat("\n     Sensitivity :", TPR)
    cat("\n     Specificity :", TNR)
    cat("\n  Pos Pred Value :", PPV)
    cat("\n  Neg Pred Value :", NPV)
    cat("\n             FPR :", FPR)
    cat("\n             FNR :", FNR, "\n")
    cat("\n'Positive' Class :", dimnames(xtab)[[1]][1], "\n")
  }
}

# ensure Risk is treated as factor
train_clean$Risk = factor(train_clean$Risk)
test_clean$Risk  = factor(test_clean$Risk)

# split predictor and response
x_train = train_clean[, colnames(train_clean)!="Risk"]
x_test  = test_clean[, colnames(test_clean)!="Risk"]

#######################################################
### Logistic Regression Model
#######################################################

logreg_model = glm(Risk~., data=train_clean, family=binomial)
print(summary(logreg_model))

# prediction using probability
test_prob = predict(logreg_model, newdata=test_clean[,colnames(x_train)], type="response")
yhat = ifelse(test_prob < 0.5, "pred_0", "pred_1")
cfmat = table(yhat, test_clean$Risk)
performance(cfmat, "Performance of Logistic Regression Model")
acc_logreg = sum(diag(cfmat)) / sum(cfmat)

# ROC Curve for Logistic Regression
roc_logreg = roc(test_clean$Risk, test_prob)

plot(roc_logreg,
     main="ROC Curve - Logistic Regression")
auc_logreg = auc(roc_logreg)
cat("\nAUC for Logistic Regression:", auc_logreg, "\n")

###################################################
### Decision Tree Model
###################################################

train_tree = train_clean
test_tree  = test_clean

train_tree[] <- lapply(train_tree, function(x){
  if(is.factor(x)) as.numeric(x) else x
})

test_tree[] <- lapply(test_tree, function(x){
  if(is.factor(x)) as.numeric(x) else x
})

# convert Risk back to factor for classification
train_tree$Risk = factor(train_tree$Risk)
test_tree$Risk  = factor(test_tree$Risk)

set.seed(5)

tree_model <- tree(Risk ~ ., data=train_tree)
tree_cv <- cv.tree(tree_model, FUN=prune.misclass)

plot(tree_cv$size,
     tree_cv$dev/nrow(train_tree),
     type="b",
     xlab="Tree Size",
     ylab="CV Misclassification Rate")

best_size <- tree_cv$size[which.min(tree_cv$dev)]
pruned_tree <- prune.misclass(tree_model, best=best_size)

plot(pruned_tree)
text(pruned_tree, pretty=0)

tree_pred = predict(pruned_tree, test_tree, type="class")
cf_tree = table(tree_pred, test_tree$Risk)
performance(cf_tree, "Performance of Decision Tree Model")
acc_tree = sum(diag(cf_tree)) / sum(cf_tree)
##################################
### Naive Bayes Model
#################################

nb_model = naiveBayes(Risk~., data=train_clean)
print(nb_model)

# prediction
nb_pred = predict(nb_model, test_clean)
cfmat = table(nb_pred, test_clean$Risk)
performance(cfmat, "Performance of Naive Bayes Model")
acc_nb = sum(diag(cfmat)) / sum(cfmat)

# ROC Curve for Naive Bayes
nb_prob = predict(nb_model, test_clean, type="raw")
roc_nb = roc(test_clean$Risk, nb_prob[,2])
plot(roc_nb,
     main="ROC Curve - Naive Bayes")
auc_nb = auc(roc_nb)
cat("\nAUC for Naive Bayes:", auc_nb, "\n")

######################################
### Linear Discriminant Analysis
######################################

lda_model = lda(Risk~., data=train_clean)
print(lda_model)

# prediction
lda_pred = predict(lda_model, test_clean)
cfmat = table(lda_pred$class, test_clean$Risk)
performance(cfmat, "Performance of LDA Model")
acc_lda = sum(diag(cfmat)) / sum(cfmat)

######################################
### KNN Model
#######################################

k_values = c(3,5,7,9,11)

best_k = 0
best_acc = 0

for(k in k_values){
  model = kknn(Risk~., train_clean, test_clean, k=k)
  pred = fitted(model)
  cf = table(pred, test_clean$Risk)
  acc = sum(diag(cf))/sum(cf)
  if(acc > best_acc){
    best_acc = acc
    best_k = k
  }
}

knn_model = kknn(Risk~., train_clean, test_clean, k=best_k)
knn_pred = fitted(knn_model)

cfmat = table(knn_pred, test_clean$Risk)
performance(cfmat, "Performance of Tuned KNN Model")
acc_knn = sum(diag(cfmat)) / sum(cfmat)


#######################################
### PCA 
#######################################

# keep only numeric predictors
x_train = train_clean[, sapply(train_clean, is.numeric)]
x_test  = test_clean[, sapply(test_clean, is.numeric)]

# remove target variable
x_train = x_train[, colnames(x_train)!="Risk"]
x_test  = x_test[, colnames(x_test)!="Risk"]

# build PCA model
pca_model = prcomp(x_train, center=TRUE, scale.=TRUE)

summary(pca_model)

# select first 10 components
train_pca = data.frame(pca_model$x[,1:10])
train_pca$Risk = train_clean$Risk

# prediction
test_pca = predict(pca_model, newdata=x_test)
test_pca = data.frame(test_pca[,1:10])
test_pca$Risk = test_clean$Risk

##############################################
### Logistic Regression with PCA
##############################################

logreg_pca = glm(Risk~., data=train_pca, family=binomial)
print(summary(logreg_pca))

# prediction
test_prob_pca = predict(logreg_pca, test_pca[,1:10], type="response")
yhat = ifelse(test_prob_pca < 0.5, "pred_0", "pred_1")
cfmat = table(yhat, test_pca$Risk)
performance(cfmat, "Performance of PCA Logistic Model")
acc_pca = sum(diag(cfmat)) / sum(cfmat)

# ROC Curve for PCA Logistic Regression
roc_pca = roc(test_pca$Risk, test_prob_pca)

plot(roc_pca,
     main="ROC Curve - PCA Logistic Regression")
auc_pca = auc(roc_pca)
cat("\nAUC for PCA Logistic Regression:", auc_pca, "\n")

##########################################
### create a table for comparison
##########################################
#print table
model_results = data.frame(
  Model = c("Logistic Regression",
            "Decision Tree",
            "Naive Bayes",
            "LDA",
            "KNN",
            "PCA Logistic Regression"),
  Accuracy = c(acc_logreg,
               acc_tree,
               acc_nb,
               acc_lda,
               acc_knn,
               acc_pca),
  AUC = c(auc_logreg,
          NA,
          auc_nb,
          NA,
          NA,
          auc_pca)
)

print(model_results)