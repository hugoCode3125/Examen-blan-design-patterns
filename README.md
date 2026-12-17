# Examen Design Pattern — Réseau de neurones artificiels

**Auteur :** Hugues Ouedraogo  
**Filière :** GLSID — ENSET Mohammedia  
**Date :** 17 décembre 2026  
**Projet Maven :** `NeuralNetwork-DesignPatterns` — Java 21, Spring Boot 4.1.1, Spring AOP / AspectJ

---

## 1. Énoncé et objectifs

L'objectif est de modéliser et d'implémenter en Java un **réseau de neurones artificiels** entièrement connecté. Un réseau (`NeuralNetwork`) est composé de couches (`Layer`), chaque couche contient des neurones (`Neuron`), et chaque neurone possède des connexions (`Connection`) vers d'autres neurones. Une connexion est définie par son poids `W` (initialement un réel entre 0 et 1), un neurone source et un neurone destination. Il existe trois types de couches : `InputLayer`, `HiddenLayer` et `OutputLayer`. Chaque neurone possède une fonction d'activation et un biais `b`.

Le neurone reçoit les sorties des neurones de la couche précédente, calcule la somme pondérée `S = Σ Xi·Wi + b`, puis transmet `S` à sa fonction d'activation pour produire sa sortie. La classe `NeuralNetwork` expose notamment `predict(double[] input)` pour prédire le vecteur de sortie.

La conception devait respecter les conditions suivantes :

| Réf. | Condition de l'énoncé | Pattern retenu |
|------|-----------------------|----------------|
| a | Famille de fonctions d'activation encapsulées et interchangeables pour les neurones | **Strategy** |
| b | Adapter une ancienne fonction d'activation implémentant une autre interface | **Adapter** |
| c | Trois états du réseau : Construction, Training et Trained, avec transitions et `predict()` réservé à l'état Trained | **State** |
| d | Notifier les composants dépendants (tableau de bord de statistiques) quand l'état change | **Observer** |
| e | Changement dynamique du comportement d'une couche par ajout de fonctionnalités | **Decorator** |
| f | Aspect chargé de la journalisation de toutes les méthodes | **Aspect AOP — LoggingAspect** |
| g | Aspect chargé de sécuriser l'application | **Aspect AOP — SecurityAspect** |

Le travail demandé est couvert par ce rapport : diagramme de classes (partie 3), implémentation (partie 5), code et tests (parties 5 et 6), et améliorations avec d'autres design patterns (partie 8).

## 2. Synthèse des choix de conception

En plus des patterns exigés, plusieurs patterns ont été ajoutés pour améliorer la conception : **Builder**, **Factory Method**, **Template Method** et l'injection de dépendances Spring.

| Besoin | Pattern | Éléments implémentés |
|--------|---------|----------------------|
| Construire un réseau couche par couche avec validation | Builder + Factory Method | `NeuralNetworkBuilder`, `LayerFactory`, `StandardLayerFactory` |
| Fonctions d'activation interchangeables (a) | Strategy | `ActivationFunction`, `SigmoidActivation`, `IdentityActivation`, `SoftmaxActivation`, `Neuron` |
| Réutiliser l'ancienne fonction tanh (b) | Adapter | `LegacyActivation`, `LegacyTanhActivation`, `LegacyActivationAdapter` |
| Trois états et transitions (c) | State | `NetworkState`, `ConstructionState`, `TrainingState`, `TrainedState`, `NeuralNetwork` |
| Notifier le tableau de bord (d) | Observer | `NetworkObserver`, `DashboardObserver`, `NeuralNetwork` |
| Enrichir une couche dynamiquement (e) | Decorator | `Layer`, `LayerDecorator`, `LoggingLayerDecorator`, `StatisticsLayerDecorator` |
| Journaliser les méthodes (f) | Aspect AOP | `LoggingAspect` (`@Aspect`, `@Around`, `@Pointcut`) |
| Sécuriser l'application (g) | Aspect AOP + contexte | `SecurityAspect`, `@Secured`, `SecurityContext` |
| Éviter la duplication dans les couches | Template Method | `AbstractLayer`, `AbstractComputingLayer` |
| Configurer et injecter les composants | Spring DI / Configuration | `NeuralNetworkConfiguration`, `@Component`, `@Bean` |

Deux décisions de conception importantes :

- **Poids initial dans [0, 1]** : le constructeur de `Connection` vérifie que le poids initial est bien compris entre 0 et 1. Lors de l'apprentissage, la rétropropagation ajuste librement les poids (sans les plafonner), ce qui est indispensable pour que la descente de gradient converge.
- **Softmax vectorielle** : `SoftmaxActivation` est une stratégie vectorielle (`isVectorWise() == true`). Elle est appliquée à tout le vecteur de la couche de sortie ; la rétropropagation utilise alors `sortie - cible` (entropie croisée). Le `StandardLayerFactory` interdit son utilisation sur une couche d'entrée ou cachée.

## 3. Diagramme de classes du modèle

Le diagramme ci-dessous présente le cœur du modèle : le réseau, sa construction (Builder et Factory Method), la hiérarchie des couches, les neurones et les connexions. La famille des fonctions d'activation (Strategy et Adapter) est détaillée en 4.1 (figure 2), les états et l'observateur en 4.3 (figures 3 et 4), les décorateurs en 4.4 et les aspects en 4.6 (figure 5).

**Figure 1 — Réseau, couches, neurones, connexions et construction.**

```mermaid
classDiagram
    direction LR

    class NeuralNetwork {
        -String name
        -List~Layer~ layers
        -List~Connection~ connections
        -Random random
        -NetworkState state
        -int epochsTrained
        -double lastLoss
        +getName() String
        +getLayers() List
        +getLayer(index) Layer
        +getStateName() String
        +fit() void
        +train(samples, epochs, learningRate) void
        +predict(input) double[]
        +forward(input) double[]
        +decorateLayer(index, decorator) Layer
        +initializeConnections() void
    }

    class NeuralNetworkBuilder {
        -LayerFactory layerFactory
        -String name
        -long seed
        +name(name) NeuralNetworkBuilder
        +seed(seed) NeuralNetworkBuilder
        +inputLayer(name, size, activation) NeuralNetworkBuilder
        +hiddenLayer(name, size, activation) NeuralNetworkBuilder
        +outputLayer(name, size, activation) NeuralNetworkBuilder
        +build() NeuralNetwork
    }

    class LayerFactory {
        <<interface>>
        +createInputLayer(name, size, activation) Layer
        +createHiddenLayer(name, size, activation) Layer
        +createOutputLayer(name, size, activation) Layer
    }

    class StandardLayerFactory {
        +createInputLayer(name, size, activation) Layer
        +createHiddenLayer(name, size, activation) Layer
        +createOutputLayer(name, size, activation) Layer
    }

    class TrainingSample {
        <<record>>
        +input() double[]
        +target() double[]
    }

    class Layer {
        <<interface>>
        +name() String
        +neurons() List
        +forward(input) double[]
        +lastOutput() double[]
        +size() int
    }

    class AbstractLayer {
        <<abstract>>
        #String name
        #List~Neuron~ neurons
        #double[] lastOutput
        #applyActivation(rawSums) double[]
    }

    class AbstractComputingLayer {
        <<abstract>>
        +forward(input) double[]
    }

    class InputLayer {
        +forward(input) double[]
    }

    class HiddenLayer

    class OutputLayer

    class Neuron {
        -int index
        -String name
        -ActivationFunction activationFunction
        -double bias
        -double output
        -List~Connection~ incomingConnections
        -List~Connection~ outgoingConnections
        +computeRawSum() double
        +getBias() double
        +setBias(bias) void
        +getOutput() double
        +setOutput(output) void
    }

    class Connection {
        -Neuron source
        -Neuron destination
        -double weight
        +getWeight() double
        +setWeight(weight) void
    }

    class ActivationFunction {
        <<interface>>
        +apply(value) double
        +applyVector(values) double[]
        +isVectorWise() boolean
        +derivative(activatedValue) double
        +name() String
    }

    NeuralNetworkBuilder ..> NeuralNetwork : crée
    NeuralNetworkBuilder --> LayerFactory : utilise
    LayerFactory <|.. StandardLayerFactory
    StandardLayerFactory ..> InputLayer : crée
    StandardLayerFactory ..> HiddenLayer : crée
    StandardLayerFactory ..> OutputLayer : crée

    NeuralNetwork "1" *-- "2..*" Layer : layers
    NeuralNetwork "1" *-- "0..*" Connection : connections
    NeuralNetwork ..> TrainingSample : train()

    Layer <|.. AbstractLayer
    AbstractLayer <|-- InputLayer
    AbstractLayer <|-- AbstractComputingLayer
    AbstractComputingLayer <|-- HiddenLayer
    AbstractComputingLayer <|-- OutputLayer
    AbstractLayer "1" o-- "1..*" Neuron : contient
    Neuron --> "1" ActivationFunction : utilise, détail figure 2
    Neuron "1" -- "0..*" Connection : incidentes
    Connection --> "1" Neuron : source
    Connection --> "1" Neuron : destination
```

**Lecture du diagramme.** `NeuralNetwork` est le point d'entrée : il possède ses couches et ses connexions. `NeuralNetworkBuilder` construit le réseau couche par couche en s'appuyant sur `LayerFactory` (Factory Method), implémentée par `StandardLayerFactory`, qui instancie `InputLayer`, `HiddenLayer` ou `OutputLayer`. Les couches suivent une hiérarchie Template Method (`Layer` → `AbstractLayer` → `AbstractComputingLayer`). Chaque `Neuron` porte une stratégie `ActivationFunction` (détaillée figure 2) et chaque `Connection` relie un neurone source à un neurone destination.

## 4. Détail des patterns

### 4.1 Strategy — fonctions d'activation interchangeables

`ActivationFunction` définit le contrat commun. Chaque fonction concrète encapsule son algorithme (`SigmoidActivation`, `IdentityActivation`, `SoftmaxActivation`) et est un bean Spring injectable. Un neurone ne connaît que l'interface ; changer de fonction revient à injecter une autre implémentation.

**Figure 2 — Famille des fonctions d'activation (Strategy) et adaptation de l'ancienne fonction tanh (Adapter).**

```mermaid
classDiagram
    direction TB

    class ActivationFunction {
        <<interface>>
        +apply(value) double
        +applyVector(values) double[]
        +isVectorWise() boolean
        +derivative(activatedValue) double
        +name() String
    }

    class SigmoidActivation {
        +apply(value) double
        +derivative(activatedValue) double
        +name() String
    }

    class IdentityActivation {
        +apply(value) double
        +derivative(activatedValue) double
        +name() String
    }

    class SoftmaxActivation {
        +applyVector(values) double[]
        +isVectorWise() boolean
        +name() String
    }

    class LegacyActivation {
        <<interface>>
        +calculer(valeur) double
    }

    class LegacyTanhActivation {
        +calculer(valeur) double
    }

    class LegacyActivationAdapter {
        -LegacyActivation legacyActivation
        +apply(value) double
        +derivative(activatedValue) double
        +name() String
    }

    class Neuron {
        -ActivationFunction activationFunction
        +computeRawSum() double
    }

    ActivationFunction <|.. SigmoidActivation
    ActivationFunction <|.. IdentityActivation
    ActivationFunction <|.. SoftmaxActivation
    ActivationFunction <|.. LegacyActivationAdapter
    LegacyActivationAdapter o-- "1" LegacyActivation : adapte
    LegacyActivation <|.. LegacyTanhActivation
    Neuron --> "1" ActivationFunction : utilise
```

```java
public interface ActivationFunction {
    double apply(double value);

    default double[] applyVector(double[] values) {
        double[] result = new double[values.length];
        for (int i = 0; i < values.length; i++) {
            result[i] = apply(values[i]);
        }
        return result;
    }

    default boolean isVectorWise() { return false; }

    /** Dérivée exprimée en fonction de la sortie déjà activée. */
    default double derivative(double activatedValue) { return 1.0; }

    String name();
}
```

`AbstractLayer.applyActivation` applique la stratégie de chaque neurone ; si tous les neurones de la couche partagent une fonction vectorielle comme Softmax, elle appelle `applyVector` sur le vecteur complet des sommes pondérées.

### 4.2 Adapter — réutilisation de l'ancienne fonction tanh

L'ancienne interface `LegacyActivation` expose `calculer(double valeur)`, différente de `ActivationFunction`. `LegacyActivationAdapter` implémente `ActivationFunction` et délègue le calcul à l'instance legacy.

```java
public class LegacyActivationAdapter implements ActivationFunction {

    private final LegacyActivation legacyActivation;

    public LegacyActivationAdapter(LegacyActivation legacyActivation) {
        if (legacyActivation == null) {
            throw new IllegalArgumentException("L'ancienne fonction d'activation ne peut pas être nulle");
        }
        this.legacyActivation = legacyActivation;
    }

    @Override
    public double apply(double value) {
        return legacyActivation.calculer(value);
    }

    @Override
    public double derivative(double activatedValue) {
        return 1.0 - activatedValue * activatedValue; // dérivée de tanh
    }

    @Override
    public String name() {
        return "LegacyTanh";
    }
}
```

### 4.3 State et Observer — états du réseau et tableau de bord

Chaque état encapsule les opérations autorisées et les transitions. `NeuralNetwork` délègue `fit()`, `train(...)` et `predict(...)` à son état courant, ce qui évite une cascade de `if` et rend les règles explicites. `DashboardObserver` est notifié à chaque changement d'état.

**Figure 3 — Diagramme de classes des états et de l'observateur.**

```mermaid
classDiagram
    direction LR

    class NeuralNetwork {
        -NetworkState state
        -List~NetworkObserver~ observers
        +addObserver(observer) void
        +removeObserver(observer) void
        +changeState(newState) void
        +fit() void
        +train(samples, epochs, learningRate) void
        +predict(input) double[]
    }

    class NetworkState {
        <<interface>>
        +name() String
        +fit(network) void
        +train(network, samples, epochs, learningRate) void
        +predict(network, input) double[]
    }

    class ConstructionState {
        +fit(network) void
        +train(network, samples, epochs, learningRate) void
        +predict(network, input) double[]
    }

    class TrainingState {
        +fit(network) void
        +train(network, samples, epochs, learningRate) void
        +predict(network, input) double[]
    }

    class TrainedState {
        +fit(network) void
        +train(network, samples, epochs, learningRate) void
        +predict(network, input) double[]
    }

    class NetworkObserver {
        <<interface>>
        +onStateChanged(network, previousState, newState) void
    }

    class DashboardObserver {
        -List~String~ events
        +onStateChanged(network, previousState, newState) void
        +getEvents() List
    }

    NeuralNetwork --> "1" NetworkState : état courant
    NeuralNetwork "1" o-- "0..*" NetworkObserver : observers
    NetworkState <|.. ConstructionState
    NetworkState <|.. TrainingState
    NetworkState <|.. TrainedState
    NetworkObserver <|.. DashboardObserver
```

**Figure 4 — Diagramme d'états du réseau.**

```mermaid
stateDiagram-v2
    [*] --> Construction
    Construction --> Training : fit()
    Training --> Trained : train(...)
    Trained --> Training : fit()
    note right of Construction : predict() interdit
    note right of Training : predict() interdit
    note right of Trained : predict() autorisé, train() interdit
```

```java
public class TrainingState implements NetworkState {

    @Override
    public void train(NeuralNetwork network, List<TrainingSample> samples,
                      int epochs, double learningRate) {
        network.trainInternal(samples, epochs, learningRate);
        network.changeState(new TrainedState());
    }

    @Override
    public double[] predict(NeuralNetwork network, double[] input) {
        throw new IllegalStateException(
                "Prédiction impossible en état Training : l'entraînement n'est pas terminé");
    }
    // ...
}
```

- **Construction** : état initial ; `fit()` initialise les connexions puis passe à `Training` ; `train()` appelle `fit()` puis entraîne. `predict()` lève `IllegalStateException`.
- **Training** : `train()` exécute la rétropropagation puis passe à `Trained` ; `predict()` reste interdit.
- **Trained** : `predict()` appelle `forward()` ; `train()` est interdit ; `fit()` réinitialise les connexions et repasse à `Training`.

`NeuralNetwork.changeState` notifie les observateurs après chaque transition :

```java
public void changeState(NetworkState newState) {
    if (newState == null) {
        throw new IllegalArgumentException("Le nouvel état ne peut pas être nul");
    }
    NetworkState previous = this.state;
    this.state = newState;
    notifyObservers(previous.name(), newState.name());
}

private void notifyObservers(String previousState, String newState) {
    for (NetworkObserver observer : new ArrayList<>(observers)) {
        observer.onStateChanged(this, previousState, newState);
    }
}
```

```java
@Component
public class DashboardObserver implements NetworkObserver {
    private final List<String> events = new ArrayList<>();

    @Override
    public void onStateChanged(NeuralNetwork network, String previousState, String newState) {
        String event = String.format(
                "Dashboard [%s] : %s -> %s | couches=%d | connexions=%d | epochs=%d",
                network.getName(), previousState, newState,
                network.getLayers().size(), network.getConnectionCount(), network.getEpochsTrained());
        events.add(event);
        log.info(event);
    }

    public List<String> getEvents() {
        return Collections.unmodifiableList(events);
    }
}
```

### 4.4 Decorator — enrichir une couche sans la modifier

`LayerDecorator` implémente `Layer` et enveloppe une autre `Layer`. Les décorateurs concrets ajoutent des responsabilités avant ou après `forward` : `LoggingLayerDecorator` journalise les entrées/sorties et compte les appels, `StatisticsLayerDecorator` calcule le minimum, le maximum et la moyenne de la dernière sortie.

```java
public abstract class LayerDecorator implements Layer {

    protected final Layer decorated;

    protected LayerDecorator(Layer decorated) {
        if (decorated == null) {
            throw new IllegalArgumentException("La couche à décorer ne peut pas être nulle");
        }
        this.decorated = decorated;
    }

    @Override public double[] forward(double[] input) { return decorated.forward(input); }
    // name(), neurons(), lastOutput(), size() délèguent aussi
}
```

L'assemblage se fait dynamiquement dans le client, sans modifier `InputLayer`, `HiddenLayer` ou `OutputLayer` :

```java
StatisticsLayerDecorator[] statistics = new StatisticsLayerDecorator[1];
network.decorateLayer(1, layer -> {
    statistics[0] = new StatisticsLayerDecorator(layer);
    return new LoggingLayerDecorator(statistics[0]);
});
double[] output = network.predict(new double[]{1, 0, 1});
```

### 4.5 Améliorations : Builder, Factory Method et Template Method

- **Builder** : `NeuralNetworkBuilder` construit le réseau couche par couche (nom, seed, `inputLayer`, `hiddenLayer`, `outputLayer`, `build()`) et valide l'architecture (au moins deux couches, première couche d'entrée, dernière couche de sortie).
- **Factory Method** : `LayerFactory` déclare les méthodes de création des couches ; `StandardLayerFactory` instancie les neurones, valide la taille et réserve les fonctions vectorielles à la sortie.
- **Template Method** : `AbstractLayer` factorise le stockage des neurones et l'application des activations ; `AbstractComputingLayer.forward` fixe le squelette du calcul (sommes pondérées puis activation) ; `InputLayer` redéfinit `forward` pour transmettre l'entrée.

```java
// NeuralNetworkBuilder.build()
for (LayerSpec spec : specifications) {
    Layer layer = switch (spec.kind()) {
        case INPUT -> layerFactory.createInputLayer(spec.name(), spec.size(), spec.activation());
        case HIDDEN -> layerFactory.createHiddenLayer(spec.name(), spec.size(), spec.activation());
        case OUTPUT -> layerFactory.createOutputLayer(spec.name(), spec.size(), spec.activation());
    };
    layers.add(layer);
}
return new NeuralNetwork(name, layers, seed);
```

```java
// AbstractComputingLayer.forward()
@Override
public double[] forward(double[] input) {
    double[] rawSums = new double[neurons.size()];
    for (int i = 0; i < neurons.size(); i++) {
        rawSums[i] = neurons.get(i).computeRawSum();
    }
    return applyActivation(rawSums);
}
```

### 4.6 Aspects AOP — journalisation et sécurité

Les deux aspects sont des composants Spring (`@Aspect`, `@Component`) activés par `@EnableAspectJAutoProxy(proxyTargetClass = true)` dans `NeuralNetworkApplication`.

**Figure 5 — Aspects AOP : journalisation et sécurité.**

```mermaid
classDiagram
    class LoggingAspect {
        +applicationMethods() void
        +logExecution(joinPoint) Object
        -isHighFrequency(joinPoint) boolean
    }
    class SecurityAspect {
        +authorize(joinPoint, secured) Object
    }
    class Secured {
        <<annotation>>
        +roles() String[]
    }
    class SecurityContext {
        +login(username, roles) void
        +logout() void
        +isAuthenticated() boolean
        +hasRole(role) boolean
    }
    class NeuralNetwork {
        +fit() void
        +train(samples, epochs, learningRate) void
        +predict(input) double[]
    }
    class ActivationFunction {
        <<interface>>
        +apply(value) double
    }
    class StandardLayerFactory
    class DashboardObserver
    class DemoRunner
    class NeuralNetworkConfiguration {
        +layerFactory() LayerFactory
        +neuralNetwork(...) NeuralNetwork
    }
    class NeuralNetworkApplication {
        +main(args) void
    }

    LoggingAspect ..> NeuralNetwork : @Around (INFO)
    LoggingAspect ..> ActivationFunction : @Around (DEBUG)
    LoggingAspect ..> StandardLayerFactory : @Around
    LoggingAspect ..> DashboardObserver : @Around
    LoggingAspect ..> DemoRunner : @Around
    SecurityAspect ..> Secured : @annotation(secured)
    SecurityAspect ..> SecurityContext : vérifie utilisateur et rôles
    NeuralNetwork ..> Secured : fit(), train(), predict()
    NeuralNetworkApplication --> NeuralNetworkConfiguration : active le contexte Spring
    NeuralNetworkConfiguration ..> NeuralNetwork : @Bean proxyfié
    DemoRunner --> NeuralNetwork : injecté (proxy AOP)
    DemoRunner --> DashboardObserver : injecté
    DemoRunner ..> SecurityContext : login / logout
```

**LoggingAspect.** Le pointcut couvre toutes les méthodes des composants applicatifs Spring (`within(ma.enset.nn..*)`) en excluant les aspects, le contexte de sécurité et la configuration. Chaque appel est tracé en entrée (`->`), en sortie avec résultat et durée (`<-`), ou en exception (`!!` au niveau WARN). Les méthodes des fonctions d'activation, appelées des milliers de fois pendant l'entraînement, sont journalisées au niveau DEBUG pour ne pas saturer la sortie ; les autres méthodes sont journalisées au niveau INFO.

```java
@Aspect
@Component
@Order(1)
public class LoggingAspect {

    @Pointcut("within(ma.enset.nn..*)"
            + " && !within(ma.enset.nn.aspect..*)"
            + " && !within(ma.enset.nn.security..*)"
            + " && !within(ma.enset.nn.config..*)")
    public void applicationMethods() {}

    @Around("applicationMethods()")
    public Object logExecution(ProceedingJoinPoint joinPoint) throws Throwable {
        String method = joinPoint.getSignature().getDeclaringType().getSimpleName()
                + "." + joinPoint.getSignature().getName();
        boolean highFrequency = isHighFrequency(joinPoint);
        trace(highFrequency, "-> {}({})", method, formatArguments(joinPoint.getArgs()));
        // ... proceed(), trace de sortie ou log.warn en cas d'exception
    }
}
```

**SecurityAspect.** L'annotation `@Secured(roles = {...})` marque les méthodes sensibles de `NeuralNetwork` :

```java
@Secured(roles = {"USER", "ADMIN"})
public void fit() { state.fit(this); }

@Secured(roles = {"ADMIN"})
public void train(List<TrainingSample> samples, int epochs, double learningRate) {
    state.train(this, samples, epochs, learningRate);
}

@Secured(roles = {"USER", "ADMIN"})
public double[] predict(double[] input) {
    return state.predict(this, input);
}
```

```java
@Aspect
@Component
@Order(2)
public class SecurityAspect {

    @Around("@annotation(secured)")
    public Object authorize(ProceedingJoinPoint joinPoint, Secured secured) throws Throwable {
        String method = joinPoint.getSignature().toShortString();
        if (!SecurityContext.isAuthenticated()) {
            throw new SecurityException(
                    "Accès refusé à " + method + " : aucun utilisateur authentifié");
        }
        for (String role : secured.roles()) {
            if (SecurityContext.hasRole(role)) {
                return joinPoint.proceed();
            }
        }
        if (secured.roles().length > 0) {
            throw new SecurityException("Accès refusé à " + method + " : rôle insuffisant");
        }
        return joinPoint.proceed();
    }
}
```

`SecurityContext` stocke l'utilisateur et ses rôles dans un `ThreadLocal`. Avec `@Order(1)` pour `LoggingAspect` et `@Order(2)` pour `SecurityAspect`, l'aspect de journalisation est le plus externe : une tentative non authentifiée est journalisée (entrée puis WARN) avant que l'aspect de sécurité ne lève `SecurityException`.

**Remarque sur la portée AOP.** Spring AOP agissant sur les proxys, les aspects interceptent les méthodes des composants gérés par Spring (`NeuralNetwork`, `StandardLayerFactory`, les fonctions d'activation, `DashboardObserver`, `DemoRunner`). Les objets `Layer`, `Neuron` et `Connection` sont créés dynamiquement par les fabriques ; leurs appels internes sont tracés indirectement par les entrées/sorties des méthodes de `NeuralNetwork`.

## 5. Implémentation Maven

Le projet est un projet Maven autonome prêt à être poussé sur GitHub, avec le `pom.xml` suivant (extrait) :

```xml
<parent>
    <groupId>org.springframework.boot</groupId>
    <artifactId>spring-boot-starter-parent</artifactId>
    <version>4.1.1</version>
    <relativePath/>
</parent>

<groupId>ma.enset</groupId>
<artifactId>neural-network-design-patterns</artifactId>
<version>1.0.0</version>

<properties>
    <java.version>21</java.version>
    <project.build.sourceEncoding>UTF-8</project.build.sourceEncoding>
</properties>

<dependencies>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter</artifactId>
    </dependency>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-aspectj</artifactId>
    </dependency>
    <dependency>
        <groupId>org.springframework.boot</groupId>
        <artifactId>spring-boot-starter-test</artifactId>
        <scope>test</scope>
    </dependency>
</dependencies>
```

### 5.1 Arborescence du projet

```text
NeuralNetwork-DesignPatterns/
├── pom.xml
├── README.md
├── .gitignore
├── Rapport-Examen-Design-Pattern-NeuralNetwork.pdf
├── rapport/                         # sources du rapport (HTML, script, sorties)
└── src/
    ├── main/java/ma/enset/nn/
    │   ├── NeuralNetworkApplication.java
    │   ├── DemoRunner.java
    │   ├── activation/              # Strategy : ActivationFunction + 3 fonctions
    │   ├── adapter/                 # Adapter : LegacyActivationAdapter
    │   ├── aspect/                  # LoggingAspect, SecurityAspect
    │   ├── config/                  # NeuralNetworkConfiguration (@Bean)
    │   ├── core/                    # NeuralNetwork, Neuron, Connection,
    │   │                            # NeuralNetworkBuilder, LayerFactory,
    │   │                            # StandardLayerFactory, TrainingSample
    │   ├── decorator/               # LayerDecorator + 2 décorateurs concrets
    │   ├── layer/                   # Layer, AbstractLayer, AbstractComputingLayer,
    │   │                            # InputLayer, HiddenLayer, OutputLayer
    │   ├── legacy/                  # LegacyActivation, LegacyTanhActivation
    │   ├── observer/                # NetworkObserver, DashboardObserver
    │   ├── security/                # Secured, SecurityContext
    │   └── state/                   # NetworkState + 3 états concrets
    ├── main/resources/application.properties
    └── test/java/ma/enset/nn/       # 8 classes de tests JUnit
```

### 5.2 Compilation et exécution

```powershell
# Depuis le dossier NeuralNetwork-DesignPatterns
mvn clean test          # compile et exécute les 31 tests
mvn clean package       # construit le jar exécutable Spring Boot
java -jar target/neural-network-design-patterns-1.0.0.jar
```

Le client `DemoRunner` construit le réseau 3-5-2 déclaré dans `NeuralNetworkConfiguration` (3 neurones d'entrée, 5 neurones cachés sigmoïdes, 2 neurones de sortie Softmax), attache le tableau de bord, tente un appel non authentifié, se connecte avec les rôles `USER` et `ADMIN`, vérifie les refus de `predict()` en Construction et Training, appelle `fit()` puis `train()`, affiche les prédictions, décore la couche cachée, utilise l'adaptateur LegacyTanh et affiche les événements du tableau de bord.

## 6. Tests

Les tests sont écrits avec JUnit Jupiter et exécutés par Maven (`mvn test`). L'intégration Spring Boot vérifie que le bean `NeuralNetwork` est bien un proxy AOP et que les aspects, les états, l'observateur et l'entraînement fonctionnent ensemble.

| Classe de test | Nombre de tests | Points vérifiés |
|----------------|-----------------|-----------------|
| `ActivationFunctionsTest` | 6 | Sigmoïde, identité, Softmax vectorielle, stabilité numérique, applyVector par défaut |
| `LegacyActivationAdapterTest` | 4 | Délégation à `LegacyTanhActivation`, dérivée tanh, null interdit |
| `AspectTest` | 3 | Sécurité (authentification et rôles) via proxy AspectJ, logs INFO/WARN, logs DEBUG des activations |
| `CoreModelTest` | 6 | Poids initial dans [0,1], somme pondérée + biais, forward, Softmax, validations du Builder/Factory |
| `DecoratorTest` | 3 | Statistiques et comptage des appels, décoration dynamique d'une couche, null interdit |
| `NeuralNetworkApplicationTest` | 1 | Contexte Spring, proxy AOP, sécurité, états, entraînement, prédictions, observateur |
| `SecurityContextTest` | 3 | Connexion, rôles, déconnexion, validation du nom d'utilisateur |
| `StateObserverTest` | 5 | Transitions Construction/Training/Trained, refus de predict, entraînement, notifications et retrait d'observateur |
| **Total** | **31** | **0 échec, 0 erreur** |

Extrait de sortie de `mvn test` :

```text
[INFO] Tests run: 6, Failures: 0, Errors: 0 -- ActivationFunctionsTest
[INFO] Tests run: 4, Failures: 0, Errors: 0 -- LegacyActivationAdapterTest
[INFO] Tests run: 3, Failures: 0, Errors: 0 -- AspectTest
[INFO] Tests run: 6, Failures: 0, Errors: 0 -- CoreModelTest
[INFO] Tests run: 3, Failures: 0, Errors: 0 -- DecoratorTest
[INFO] Tests run: 1, Failures: 0, Errors: 0 -- NeuralNetworkApplicationTest
[INFO] Tests run: 3, Failures: 0, Errors: 0 -- SecurityContextTest
[INFO] Tests run: 5, Failures: 0, Errors: 0 -- StateObserverTest
[INFO] Tests run: 31, Failures: 0, Errors: 0, Skipped: 0
[INFO] BUILD SUCCESS
```

## 7. Résultat de l'exécution

Le résultat complet de la démonstration est enregistré dans `rapport/demo-output.txt`. Extraits significatifs :

```text
INFO  ma.enset.nn.DemoRunner - Réseau 'Reseau-3-5-2' : 3 couches, 0 connexions, état initial = Construction
WARN  ma.enset.nn.aspect.LoggingAspect - !! NeuralNetwork.predict a levé SecurityException : Accès refusé à NeuralNetwork.predict(..) : aucun utilisateur authentifié
INFO  ma.enset.nn.DemoRunner - Accès non authentifié refusé : Accès refusé à NeuralNetwork.predict(..) : aucun utilisateur authentifié
INFO  ma.enset.nn.DemoRunner - Prédiction en état Construction refusée : Prédiction impossible en état Construction : le réseau n'est pas entraîné
INFO  m.e.nn.observer.DashboardObserver - Dashboard [Reseau-3-5-2] : Construction -> Training | couches=3 | connexions=25 | epochs=0
INFO  ma.enset.nn.DemoRunner - Après fit() : état = Training, 25 connexions initialisées
INFO  ma.enset.nn.DemoRunner - Prédiction en état Training refusée : Prédiction impossible en état Training : l'entraînement n'est pas terminé
INFO  m.e.nn.observer.DashboardObserver - Dashboard [Reseau-3-5-2] : Training -> Trained | couches=3 | connexions=25 | epochs=2000
INFO  ma.enset.nn.DemoRunner - Après train() : état = Trained, epochs = 2000, loss = 0.000240
INFO  ma.enset.nn.DemoRunner - entrée=[0.0, 0.0, 1.0] -> sortie=[0.999674, 0.000326] -> classe prédite=0 (classe attendue=0)
INFO  ma.enset.nn.DemoRunner - entrée=[0.0, 1.0, 1.0] -> sortie=[0.999747, 0.000253] -> classe prédite=0 (classe attendue=0)
INFO  ma.enset.nn.DemoRunner - entrée=[1.0, 0.0, 1.0] -> sortie=[0.000166, 0.999834] -> classe prédite=1 (classe attendue=1)
INFO  ma.enset.nn.DemoRunner - entrée=[1.0, 1.0, 1.0] -> sortie=[0.000212, 0.999788] -> classe prédite=1 (classe attendue=1)
INFO  ma.enset.nn.DemoRunner - Couche cachée décorée : sortie=[0.000166, 0.999834], min=0.177816, max=0.925969, moyenne=0.609489
INFO  ma.enset.nn.DemoRunner - LegacyTanh(-1.0) = -0.761594 (dérivée en sortie = 0.419974)
INFO  ma.enset.nn.DemoRunner - LegacyTanh(0.0) = 0.000000 (dérivée en sortie = 1.000000)
INFO  ma.enset.nn.DemoRunner - LegacyTanh(1.0) = 0.761594 (dérivée en sortie = 0.419974)
INFO  ma.enset.nn.DemoRunner - Dashboard [Reseau-3-5-2] : Construction -> Training | couches=3 | connexions=25 | epochs=0
INFO  ma.enset.nn.DemoRunner - Dashboard [Reseau-3-5-2] : Training -> Trained | couches=3 | connexions=25 | epochs=2000
```

On observe bien : le refus de sécurité avant authentification, le refus de `predict()` en Construction et en Training, les notifications de l'observateur lors des deux transitions, la convergence de l'entraînement (loss ≈ 2,4 × 10⁻⁴) avec 100 % des exemples correctement classés, l'enrichissement dynamique de la couche cachée et la réutilisation de l'ancienne fonction tanh via l'adaptateur.

## 8. Améliorations apportées (question 4)

Au-delà des patterns exigés (Strategy, Adapter, State, Observer, Decorator et les deux aspects), les améliorations suivantes ont été intégrées :

1. **Builder** (`NeuralNetworkBuilder`) : construction fluide et lisible d'un réseau, avec validation de l'ordre des couches.
2. **Factory Method** (`LayerFactory`, `StandardLayerFactory`) : centralisation de la création des couches et des neurones, validation des tailles et des fonctions d'activation.
3. **Template Method** (`AbstractLayer`, `AbstractComputingLayer`) : factorisation du stockage des neurones et du squelette de calcul `forward`, avec points d'extension pour `InputLayer`, `HiddenLayer` et `OutputLayer`.
4. **Injection de dépendances Spring** (`NeuralNetworkConfiguration`, `@Component`, `@Bean`) : les fonctions d'activation, la fabrique, le tableau de bord et le réseau sont des beans ; le réseau est proxyfié pour appliquer les aspects.
5. **Validation et robustesse** : poids initial dans [0, 1], dimensions d'entrée/cible vérifiées pendant l'entraînement, tailles de couches positives, activation non nulle, Softmax réservée à la sortie, gestion propre des exceptions.
6. **Visualisation par décorateurs** : `LoggingLayerDecorator` et `StatisticsLayerDecorator` peuvent être empilés à l'exécution sur n'importe quelle couche.
7. **Tests automatisés et projet Maven** : 31 tests JUnit, build reproductible, jar exécutable Spring Boot, `.gitignore` prêt pour un dépôt GitHub.

Comme perspectives non implémentées, on pourrait ajouter l'arrêt précoce (early stopping), l'entraînement par mini-lots, la sauvegarde/restauration des poids ou une API REST d'exposition du modèle.

## 9. Conclusion

Le modèle implémente fidèlement le réseau de neurones décrit dans l'énoncé : couches d'entrée, cachées et de sortie, neurones avec biais et fonction d'activation, connexions pondérées, propagation avant et rétropropagation. Les patterns **Strategy**, **Adapter**, **State**, **Observer**, **Decorator** et les aspects AOP **LoggingAspect** et **SecurityAspect** répondent aux conditions a à g. Les patterns complémentaires **Builder**, **Factory Method**, **Template Method** et l'injection Spring rendent la conception plus modulaire, testable et maintenable, comme le confirment les 31 tests et l'exécution de démonstration.
