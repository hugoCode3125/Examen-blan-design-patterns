package ma.enset.nn.aspect;

import ma.enset.nn.security.Secured;
import ma.enset.nn.security.SecurityContext;
import org.aspectj.lang.ProceedingJoinPoint;
import org.aspectj.lang.annotation.Around;
import org.aspectj.lang.annotation.Aspect;
import org.springframework.core.annotation.Order;
import org.springframework.stereotype.Component;

/**
 * Aspect de sécurité : contrôle l'authentification et les rôles avant l'exécution
 * des méthodes annotées avec {@link Secured}.
 */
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

        String[] requiredRoles = secured.roles();
        if (requiredRoles.length > 0) {
            boolean granted = false;
            for (String role : requiredRoles) {
                if (SecurityContext.hasRole(role)) {
                    granted = true;
                    break;
                }
            }
            if (!granted) {
                throw new SecurityException(
                        "Accès refusé à " + method + " pour l'utilisateur '"
                                + SecurityContext.currentUsername()
                                + "' : rôle requis parmi " + java.util.Arrays.toString(requiredRoles));
            }
        }

        return joinPoint.proceed();
    }
}
