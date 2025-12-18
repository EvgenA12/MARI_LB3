import numpy as np
import customtkinter as ctk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import time
from typing import Callable, Tuple, List
import threading


class ABC:
    """Artificial Bee Colony Algorithm"""
    
    def __init__(
        self,
        objective_func: Callable,
        n_dimensions: int,
        bounds: Tuple[float, float],
        n_food_sources: int = 20,
        limit: int = 150,
        max_iterations: int = 500,
        seed: int = None
    ): 
        self.objective_func = objective_func
        self.n_dimensions = n_dimensions
        self.bounds = bounds
        self.n_food_sources = n_food_sources
        self.limit = limit
        self.max_iterations = max_iterations
        
        if seed is not None:
            np.random.seed(seed)
        
        # Ініціалізація джерел їжі (позицій)
        self.food_sources = np.random.uniform(
            bounds[0], bounds[1], 
            (n_food_sources, n_dimensions)
        )
        
        # Оцінка якості кожного джерела
        self.fitness = np.array([self._calculate_fitness(pos) for pos in self.food_sources])
        
        # Лічильник невдалих спроб для кожного джерела
        self.trial = np.zeros(n_food_sources)
        
        # Глобально найкраще рішення
        best_idx = np.argmin(self.fitness)
        self.global_best_position = self.food_sources[best_idx].copy()
        self.global_best_fitness = self.fitness[best_idx]
        
        # Історія збіжності
        self.convergence_history = []
        
    def _calculate_fitness(self, position: np.ndarray) -> float:
        """
        Обчислення fitness (чим менше значення функції, тим краще)
        Використовуємо трансформацію для мінімізації
        """
        obj_value = self.objective_func(position)
        # Для мінімізації: менше значення = краще fitness
        if obj_value >= 0:
            fitness = 1 / (1 + obj_value)
        else:
            fitness = 1 + abs(obj_value)
        return fitness
    
    def _get_objective_value(self, fitness: float) -> float:
        """Зворотня трансформація fitness -> objective value"""
        if fitness > 1:
            return -(fitness - 1)
        else:
            return (1 / fitness) - 1
    
    def _employed_bee_phase(self):
        """Фаза employed bees - пошук навколо поточних джерел"""
        for i in range(self.n_food_sources):
            # Вибір випадкової розмірності для модифікації
            j = np.random.randint(0, self.n_dimensions)
            
            # Вибір випадкового сусіднього джерела (k != i)
            k = np.random.choice([idx for idx in range(self.n_food_sources) if idx != i])
            
            # Генерація нового кандидата
            phi = np.random.uniform(-1, 1)
            new_position = self.food_sources[i].copy()
            new_position[j] = self.food_sources[i][j] + phi * (
                self.food_sources[i][j] - self.food_sources[k][j]
            )
            
            # Обмеження позиції в межах bounds
            new_position = np.clip(new_position, self.bounds[0], self.bounds[1])
            
            # Обчислення fitness нового рішення
            new_fitness = self._calculate_fitness(new_position)
            
            # Жадібний відбір
            if new_fitness > self.fitness[i]:
                self.food_sources[i] = new_position
                self.fitness[i] = new_fitness
                self.trial[i] = 0
            else:
                self.trial[i] += 1
    
    def _calculate_probabilities(self) -> np.ndarray:
        """Обчислення ймовірностей вибору джерел для onlooker bees"""
        # Ймовірність пропорційна fitness
        fitness_sum = np.sum(self.fitness)
        if fitness_sum == 0:
            return np.ones(self.n_food_sources) / self.n_food_sources
        probabilities = self.fitness / fitness_sum
        return probabilities
    
    def _onlooker_bee_phase(self):
        """Фаза onlooker bees - вибір кращих джерел з ймовірністю"""
        probabilities = self._calculate_probabilities()
        
        for _ in range(self.n_food_sources):
            # Вибір джерела з ймовірністю (рулеткою)
            i = np.random.choice(self.n_food_sources, p=probabilities)
            
            # Вибір випадкової розмірності
            j = np.random.randint(0, self.n_dimensions)
            
            # Вибір випадкового сусіднього джерела
            k = np.random.choice([idx for idx in range(self.n_food_sources) if idx != i])
            
            # Генерація нового кандидата
            phi = np.random.uniform(-1, 1)
            new_position = self.food_sources[i].copy()
            new_position[j] = self.food_sources[i][j] + phi * (
                self.food_sources[i][j] - self.food_sources[k][j]
            )
            
            # Обмеження позиції
            new_position = np.clip(new_position, self.bounds[0], self.bounds[1])
            
            # Обчислення fitness
            new_fitness = self._calculate_fitness(new_position)
            
            # Жадібний відбір
            if new_fitness > self.fitness[i]:
                self.food_sources[i] = new_position
                self.fitness[i] = new_fitness
                self.trial[i] = 0
            else:
                self.trial[i] += 1
    
    def _scout_bee_phase(self):
        """Фаза scout bees - заміна виснажених джерел"""
        for i in range(self.n_food_sources):
            if self.trial[i] >= self.limit:
                # Генерація нового випадкового джерела
                self.food_sources[i] = np.random.uniform(
                    self.bounds[0], self.bounds[1], self.n_dimensions
                )
                self.fitness[i] = self._calculate_fitness(self.food_sources[i])
                self.trial[i] = 0
    
    def _update_global_best(self):
        """Оновлення глобально найкращого рішення"""
        best_idx = np.argmax(self.fitness)
        if self.fitness[best_idx] > self.global_best_fitness:
            self.global_best_fitness = self.fitness[best_idx]
            self.global_best_position = self.food_sources[best_idx].copy()
    
    def optimize(self) -> Tuple[np.ndarray, float, List[float]]:
        """
        Запуск оптимізації
        
        Returns:
            best_position: Найкраща знайдена позиція
            best_value: Найкраще значення функції
            convergence_history: Історія збіжності
        """
        self.convergence_history = []
        
        for iteration in range(self.max_iterations):
            # Три фази ABC
            self._employed_bee_phase()
            self._onlooker_bee_phase()
            self._scout_bee_phase()
            
            # Оновлення глобального best
            self._update_global_best()
            
            # Збереження історії
            best_value = self._get_objective_value(self.global_best_fitness)
            self.convergence_history.append(best_value)
        
        best_value = self._get_objective_value(self.global_best_fitness)
        return self.global_best_position, best_value, self.convergence_history


def sphere_function(x: np.ndarray) -> float:
    """Сферична функція: f(x) = sum(x_i^2)"""
    return np.sum(x**2)


class ABCApp(ctk.CTk):
    """GUI застосунок для ABC оптимізації"""
    
    def __init__(self):
        super().__init__()
        
        self.title("ABC Optimizer - Лабораторна робота №3")
        self.geometry("1400x900")
        
        # Налаштування теми
        ctk.set_appearance_mode("dark")
        ctk.set_default_color_theme("blue")
        
        # Змінні для зберігання результатів
        self.all_runs_history = []
        self.all_runs_results = []
        self.is_running = False
        
        self._create_widgets()
        
    def _create_widgets(self):
        """Створення всіх віджетів"""
        
        # Ліва панель - параметри
        left_frame = ctk.CTkFrame(self, width=300)
        left_frame.pack(side="left", fill="y", padx=10, pady=10)
        left_frame.pack_propagate(False)
        
        # Заголовок
        title_label = ctk.CTkLabel(
            left_frame, 
            text="Параметри ABC",
            font=ctk.CTkFont(size=20, weight="bold")
        )
        title_label.pack(pady=20)
        
        # Параметри алгоритму
        params_frame = ctk.CTkFrame(left_frame)
        params_frame.pack(fill="x", padx=10, pady=10)
        
        # Кількість джерел їжі
        ctk.CTkLabel(params_frame, text="Кількість джерел (SN):").pack(pady=5)
        self.n_sources_var = ctk.IntVar(value=20)
        ctk.CTkEntry(params_frame, textvariable=self.n_sources_var).pack(pady=5)
        
        # Розмірність
        ctk.CTkLabel(params_frame, text="Розмірність (d):").pack(pady=5)
        self.dimensions_var = ctk.IntVar(value=30)
        ctk.CTkEntry(params_frame, textvariable=self.dimensions_var).pack(pady=5)
        
        # Limit
        ctk.CTkLabel(params_frame, text="Limit (невдалих спроб):").pack(pady=5)
        self.limit_var = ctk.IntVar(value=150)
        ctk.CTkEntry(params_frame, textvariable=self.limit_var).pack(pady=5)
        
        # Максимум ітерацій
        ctk.CTkLabel(params_frame, text="Максимум ітерацій:").pack(pady=5)
        self.max_iter_var = ctk.IntVar(value=500)
        ctk.CTkEntry(params_frame, textvariable=self.max_iter_var).pack(pady=5)
        
        # Кількість прогонів
        ctk.CTkLabel(params_frame, text="Кількість прогонів:").pack(pady=5)
        self.n_runs_var = ctk.IntVar(value=10)
        ctk.CTkEntry(params_frame, textvariable=self.n_runs_var).pack(pady=5)
        
        # Кнопки
        buttons_frame = ctk.CTkFrame(left_frame)
        buttons_frame.pack(fill="x", padx=10, pady=20)
        
        self.start_button = ctk.CTkButton(
            buttons_frame,
            text="▶ Запустити",
            command=self._start_optimization,
            fg_color="green",
            hover_color="darkgreen"
        )
        self.start_button.pack(pady=5, fill="x")
        
        self.stop_button = ctk.CTkButton(
            buttons_frame,
            text="⬛ Зупинити",
            command=self._stop_optimization,
            fg_color="red",
            hover_color="darkred",
            state="disabled"
        )
        self.stop_button.pack(pady=5, fill="x")
        
        clear_button = ctk.CTkButton(
            buttons_frame,
            text="🗑 Очистити",
            command=self._clear_results
        )
        clear_button.pack(pady=5, fill="x")
        
        # Прогрес
        self.progress_label = ctk.CTkLabel(
            left_frame,
            text="Готовий до запуску",
            font=ctk.CTkFont(size=12)
        )
        self.progress_label.pack(pady=10)
        
        self.progress_bar = ctk.CTkProgressBar(left_frame)
        self.progress_bar.pack(fill="x", padx=10, pady=5)
        self.progress_bar.set(0)
        
        # Права панель - результати та графіки
        right_frame = ctk.CTkFrame(self)
        right_frame.pack(side="right", fill="both", expand=True, padx=10, pady=10)
        
        # Вкладки
        self.tabview = ctk.CTkTabview(right_frame)
        self.tabview.pack(fill="both", expand=True)
        
        # Вкладка зі статистикою
        self.tabview.add("Статистика")
        self.stats_text = ctk.CTkTextbox(
            self.tabview.tab("Статистика"),
            font=ctk.CTkFont(family="Courier", size=12)
        )
        self.stats_text.pack(fill="both", expand=True, padx=10, pady=10)
        
        # Вкладка з графіком збіжності
        self.tabview.add("Графік збіжності")
        self.convergence_frame = ctk.CTkFrame(self.tabview.tab("Графік збіжності"))
        self.convergence_frame.pack(fill="both", expand=True)
        
    def _start_optimization(self):
        """Запуск оптимізації в окремому потоці"""
        if self.is_running:
            return
        
        self.is_running = True
        self.start_button.configure(state="disabled")
        self.stop_button.configure(state="normal")
        
        # Очистити попередні результати
        self.all_runs_history = []
        self.all_runs_results = []
        
        # Запустити в окремому потоці
        thread = threading.Thread(target=self._run_optimization)
        thread.daemon = True
        thread.start()
        
    def _stop_optimization(self):
        """Зупинка оптимізації"""
        self.is_running = False
        self.start_button.configure(state="normal")
        self.stop_button.configure(state="disabled")
        self.progress_label.configure(text="Зупинено користувачем")
        
    def _run_optimization(self):
        """Виконання серії прогонів оптимізації"""
        try:
            n_runs = self.n_runs_var.get()
            n_sources = self.n_sources_var.get()
            dimensions = self.dimensions_var.get()
            limit = self.limit_var.get()
            max_iter = self.max_iter_var.get()
            
            bounds = (-100.0, 100.0)
            
            for run in range(n_runs):
                if not self.is_running:
                    break
                
                # Оновлення прогресу
                self.progress_label.configure(text=f"Прогон {run + 1}/{n_runs}")
                self.progress_bar.set((run + 1) / n_runs)
                
                # Запуск ABC
                seed = run + 42  # Різні seed для кожного прогону
                start_time = time.time()
                
                abc = ABC(
                    objective_func=sphere_function,
                    n_dimensions=dimensions,
                    bounds=bounds,
                    n_food_sources=n_sources,
                    limit=limit,
                    max_iterations=max_iter,
                    seed=seed
                )
                
                best_position, best_value, history = abc.optimize()
                elapsed_time = time.time() - start_time
                
                # Збереження результатів
                self.all_runs_history.append(history)
                self.all_runs_results.append({
                    'run': run + 1,
                    'best_value': best_value,
                    'best_position': best_position,
                    'time': elapsed_time,
                    'seed': seed
                })
            
            if self.is_running:
                # Відображення результатів
                self._display_results()
                self._plot_convergence()
                self.progress_label.configure(text="✓ Завершено!")
            
        except Exception as e:
            self.progress_label.configure(text=f"Помилка: {str(e)}")
        finally:
            self.is_running = False
            self.start_button.configure(state="normal")
            self.stop_button.configure(state="disabled")
    
    def _display_results(self):
        """Відображення статистики результатів"""
        self.stats_text.delete("1.0", "end")
        
        if not self.all_runs_results:
            self.stats_text.insert("1.0", "Немає результатів для відображення")
            return
        
        # Збір статистики
        best_values = [r['best_value'] for r in self.all_runs_results]
        times = [r['time'] for r in self.all_runs_results]
        
        best = np.min(best_values)
        worst = np.max(best_values)
        mean = np.mean(best_values)
        std = np.std(best_values)
        mean_time = np.mean(times)
        total_time = np.sum(times)
        
        # Формування тексту
        output = "=" * 70 + "\n"
        output += f"{'СТАТИСТИКА ОСТАННЬОЇ СЕРІЇ':^70}\n"
        output += "=" * 70 + "\n\n"
        
        output += f"Кількість прогонів: {len(self.all_runs_results)}\n"
        output += f"Розмірність: {self.dimensions_var.get()}\n"
        output += f"Кількість джерел: {self.n_sources_var.get()}\n"
        output += f"Limit: {self.limit_var.get()}\n"
        output += f"Ітерацій: {self.max_iter_var.get()}\n\n"
        
        output += "-" * 70 + "\n"
        output += "РЕЗУЛЬТАТИ\n"
        output += "-" * 70 + "\n\n"
        
        output += f"Найкраще значення:  {best:.6e}\n"
        output += f"Середнє значення:   {mean:.6e} ± {std:.6e}\n"
        output += f"Найгірше значення:  {worst:.6e}\n\n"
        
        output += f"Середній час:       {mean_time:.4f} сек\n"
        output += f"Загальний час:      {total_time:.4f} сек\n\n"
        
        output += "-" * 70 + "\n"
        output += "НАЙКРАЩИЙ РОЗВ'ЯЗОК\n"
        output += "-" * 70 + "\n\n"
        
        best_run = self.all_runs_results[np.argmin(best_values)]
        output += f"f(x*) = {best_run['best_value']:.6e}\n\n"
        output += "Координати x*:\n"
        for i, val in enumerate(best_run['best_position'][:10]):  # Показати перші 10
            output += f"  x_{i+1:2d} = {val:+.6e}\n"
        if len(best_run['best_position']) > 10:
            output += f"  ... (всього {len(best_run['best_position'])} координат)\n"
        
        output += "\n" + "-" * 70 + "\n"
        output += "ДЕТАЛІ ПО КОЖНОМУ ПРОГОНУ\n"
        output += "-" * 70 + "\n\n"
        
        for result in self.all_runs_results:
            output += f"Прогон {result['run']:2d}: "
            output += f"f(x) = {result['best_value']:.6e}, "
            output += f"час = {result['time']:.4f} сек\n"
        
        output += "\n" + "=" * 70 + "\n"
        
        self.stats_text.insert("1.0", output)
    
    def _plot_convergence(self):
        """Побудова графіку збіжності"""
        # Очистити попередній графік
        for widget in self.convergence_frame.winfo_children():
            widget.destroy()
        
        if not self.all_runs_history:
            return
        
        # Створення фігури
        fig = Figure(figsize=(10, 6), dpi=100)
        ax = fig.add_subplot(111)
        
        # Побудова кривих збіжності для всіх прогонів
        for i, history in enumerate(self.all_runs_history):
            ax.plot(
                history, 
                alpha=0.3, 
                color='blue',
                linewidth=1
            )
        
        # Середня крива
        histories_array = np.array(self.all_runs_history)
        mean_history = np.mean(histories_array, axis=0)
        ax.plot(
            mean_history,
            color='red',
            linewidth=2,
            label='Середнє'
        )
        
        ax.set_xlabel('Ітерація', fontsize=12)
        ax.set_ylabel('Значення функції (log)', fontsize=12)
        ax.set_title('Графік збіжності ABC', fontsize=14, fontweight='bold')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Вбудовування в Tkinter
        canvas = FigureCanvasTkAgg(fig, master=self.convergence_frame)
        canvas.draw()
        canvas.get_tk_widget().pack(fill="both", expand=True)
    
    def _clear_results(self):
        """Очистка результатів"""
        self.all_runs_history = []
        self.all_runs_results = []
        self.stats_text.delete("1.0", "end")
        for widget in self.convergence_frame.winfo_children():
            widget.destroy()
        self.progress_bar.set(0)
        self.progress_label.configure(text="Готовий до запуску")


if __name__ == "__main__":
    app = ABCApp()
    app.mainloop()
