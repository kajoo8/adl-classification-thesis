# =============================================================================================================================== #
# X_train, X_test = normalize_per_sample(X_train, X_test)
# sample_original = X_train[1]
# sample_augmented = augment_time_series(sample_original)

# time = np.arange(sample_original.shape[0])
# dofs = sample_original.shape[1]
# colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

# plt.figure(figsize=(14, 8))
# for i in range(dofs):
#     plt.subplot(3, 2, i + 1)
#     plt.plot(time, sample_original[:, i], label='Oryginał', color=colors[i], linestyle='-')
#     plt.plot(time, sample_augmented[:, i], label='Augmentacja', color=colors[i], linestyle='--')
#     plt.title(f'DOF {i+1}')
#     plt.xlabel('Czas (ramka)')
#     plt.ylabel('Wartość')
#     plt.legend()
#     plt.grid(True)

# plt.tight_layout()
# plt.suptitle("Porównanie oryginalnego i zaugmentowanego sygnału", fontsize=16, y=1.02)
# plt.show()
# =============================================================================================================================== #




# =============================================================================================================================== #
# from ipywidgets import interact, IntSlider

# def plot_comparison(dof, i, j):
#     # Odejmujemy 1, ponieważ indeksy zaczynają się od 0
#     dof_idx = dof - 1
#     i_idx = i - 1
#     j_idx = j - 1

#     sample_i = X_train[i_idx]
#     sample_j = X_test[j_idx]
#     time = np.arange(sample_i.shape[0])
#     colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red', 'tab:purple']

#     plt.figure(figsize=(10, 5))
#     plt.scatter(time, sample_i[:, dof_idx], label=f'Train sample {i} klasy {y_train[i]}', color=colors[dof_idx], marker='o', alpha=0.7)
#     plt.scatter(time, sample_j[:, dof_idx], label=f'Test sample {j} klasy {y_test[j]}', color=colors[dof_idx], marker='x', alpha=0.7)
#     plt.title(f'DOF {dof} – Porównanie próbek {i} (train) i {j} (test)')
#     plt.xlabel('Czas (ramka)')
#     plt.ylabel('Wartość cechy')
#     plt.grid(True)
#     plt.legend()
#     plt.tight_layout()
#     plt.show()

# # Interaktywny wykres ze sliderami od 1
# interact(
#     plot_comparison,
#     dof=IntSlider(min=1, max=5, step=1, value=1, description='DOF'),
#     i=IntSlider(min=1, max=len(X_train), step=1, value=1, description='Train i'),
#     j=IntSlider(min=1, max=len(X_test), step=1, value=1, description='Test j')
# )
# =============================================================================================================================== #
