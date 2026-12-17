package ma.enset.nn.security;

/**
 * Marque une méthode comme nécessitant un utilisateur authentifié.
 * Si des rôles sont précisés, l'utilisateur doit posséder au moins l'un d'eux.
 */
import java.lang.annotation.ElementType;
import java.lang.annotation.Retention;
import java.lang.annotation.RetentionPolicy;
import java.lang.annotation.Target;

@Target(ElementType.METHOD)
@Retention(RetentionPolicy.RUNTIME)
public @interface Secured {

    String[] roles() default {};
}
